package dev.g4f.android.container;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.os.Binder;
import android.os.Build;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.os.PowerManager;
import android.util.Log;

import androidx.annotation.Nullable;

import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.regex.Pattern;

/** Foreground owner of the Debian container, its PTY sessions and wake lock. */
public final class ContainerService extends Service {

    public interface Listener {
        void onProgress(String message);

        void onState(String state);

        void onTerminalData(int sessionId, byte[] data);

        void onTerminalExit(int sessionId, int exitCode, boolean stopped);

        void onSessionsChanged();
    }

    /** Result of reading the tool catalog from `sandbox-cli list`. */
    public interface StoreListCallback {
        void onResult(String output);

        void onError(String message);
    }

    public final class LocalBinder extends Binder {
        public ContainerService getService() {
            return ContainerService.this;
        }
    }

    private static final String TAG = "g4f-container";
    private static final String CHANNEL_ID = "g4f-container";
    private static final int NOTIFICATION_ID = 4701;
    private static final Pattern SAFE_TOOL = Pattern.compile("[a-z0-9][a-z0-9-]{0,40}");
    // /g4f-bin entries include scripts such as build-android.sh.
    private static final Pattern SAFE_BIN = Pattern.compile("[A-Za-z0-9][A-Za-z0-9._+-]{0,63}");

    private final LocalBinder binder = new LocalBinder();
    private final ExecutorService executor = Executors.newCachedThreadPool();
    private final AtomicInteger nextSessionId = new AtomicInteger(1);
    private final Map<Integer, TerminalSession> sessions = new LinkedHashMap<>();
    private final Map<Integer, String> sessionLabels = new LinkedHashMap<>();
    // Hidden PTY used to read `sandbox-cli list`; never rendered as a tab.
    private final Map<Integer, TerminalSession> captureSessions = new LinkedHashMap<>();
    private final List<Listener> listeners = new ArrayList<>();
    private final Set<Integer> stoppedSessions = new HashSet<>();

    private ContainerManager manager;
    private PowerManager.WakeLock wakeLock;
    private volatile boolean installing;
    /** Refreshing the app's own files next to an existing container. */
    private volatile boolean updatingAppFiles;
    private boolean startAfterUpdate;
    private volatile boolean servicesStopped;
    private volatile String provisioningError;
    /** The running "setup" session installs the desktop too. */
    private volatile boolean setupWithDesktop;

    @Override
    public void onCreate() {
        super.onCreate();
        try {
            manager = new ContainerManager(this);
        } catch (Exception error) {
            Log.e(TAG, "Cannot initialize container manager", error);
            notifyState("Error: " + error.getMessage());
        }
        PowerManager powerManager = (PowerManager) getSystemService(Context.POWER_SERVICE);
        if (powerManager != null) {
            wakeLock = powerManager.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "g4f:container");
            wakeLock.acquire();
        }
        startForeground(NOTIFICATION_ID, buildNotification("Container service starting"));
        updateAppFilesIfNeeded();
        notifyState(stateText());
    }

    @Nullable
    @Override
    public IBinder onBind(Intent intent) {
        return binder;
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        return START_STICKY;
    }

    @Override
    public void onDestroy() {
        closeAllSessions();
        synchronized (captureSessions) {
            for (TerminalSession session : captureSessions.values()) session.close();
            captureSessions.clear();
        }
        if (wakeLock != null && wakeLock.isHeld()) wakeLock.release();
        executor.shutdownNow();
        super.onDestroy();
    }

    public ContainerManager manager() {
        return manager;
    }

    public void registerListener(Listener listener) {
        synchronized (listeners) {
            if (!listeners.contains(listener)) listeners.add(listener);
        }
        notifyState(stateText());
        notifySessionsChanged();
    }

    public void unregisterListener(Listener listener) {
        synchronized (listeners) {
            listeners.remove(listener);
        }
    }

    /** Bring up the API and Desktop when an already-provisioned app reconnects. */
    public void autoStartIfReady() {
        if (manager == null || !manager.isInstalled()) return;
        if (updatingAppFiles) {
            startAfterUpdate = true;
            return;
        }
        if (!manager.isProvisioned()) return;
        if (installing || isProvisioningRunning() || servicesStopped) return;
        try {
            manager.writeLaunchers();
        } catch (Exception error) {
            Log.w(TAG, "Could not refresh launchers", error);
        }
        autoStartServices();
    }

    /** After an app update the container is kept; only the app's own files
     *  around it are refreshed. Called from onCreate, before any session can
     *  use them. Problems must not keep the container from starting. */
    private void updateAppFilesIfNeeded() {
        if (manager == null || !manager.needsAppFilesUpdate()) return;
        updatingAppFiles = true;
        executor.execute(() -> {
            try {
                manager.updateAppFiles(this::notifyProgress);
                notifyProgress("Container updated; your files and tools were kept");
            } catch (Exception error) {
                Log.e(TAG, "Could not refresh the app files", error);
                notifyProgress("Container update incomplete: " + error.getMessage());
            }
            // On the main thread, like autoStartIfReady(), so a start request
            // cannot slip in between the two flags.
            new Handler(Looper.getMainLooper()).post(() -> {
                updatingAppFiles = false;
                notifyState(stateText());
                if (startAfterUpdate) autoStartIfReady();
                notifySessionsChanged();
            });
        });
    }

    private String notInstalledMessage() {
        return manager == null ? "Container unavailable" : manager.installProblem();
    }

    public String stateText() {
        if (manager == null) return "Container unavailable";
        if (installing) return "Installing container…";
        if (updatingAppFiles) return "Updating container…";
        if (!manager.isInstalled()) return notInstalledMessage();
        if (provisioningError != null) return provisioningError;
        if (!manager.isProvisioned()) return "Provisioning gpt4free…";
        if (servicesStopped) return "Container stopped — tap API or Desktop to start";
        return manager.isDesktopInstalled()
                ? "Ready — desktop installed"
                : "Ready — desktop optional";
    }

    /** True while the files are installing or the setup scripts are running.
     *  Tapping Install again in that window either does nothing or, worse,
     *  resets the rootfs a second time. The UI uses this to disable/confirm. */
    public boolean isBusy() {
        return installing || isProvisioningRunning();
    }

    /** True when the container is installed and base provisioning finished. */
    public boolean isReady() {
        return manager != null && manager.isInstalled() && manager.isProvisioned()
                && !isBusy();
    }

    /** True when Install would delete a container that was already set up,
     *  even if something currently keeps it from being ready. */
    public boolean hasContainer() {
        return manager != null && manager.isProvisioned();
    }

    /** Download and extract the filesystem. Runs off the main thread. */
    public void install(final boolean withDesktop) {
        if (manager == null || installing) return;
        if (isProvisioningRunning()) {
            notifyProgress("Provisioning is still running; wait before reinstalling");
            return;
        }
        provisioningError = null;
        servicesStopped = false;
        installing = true;
        notifyState(stateText());
        executor.execute(() -> {
            try {
                manager.install(withDesktop, message -> {
                    for (Listener listener : snapshotListeners()) listener.onProgress(message);
                });
                notifyState(stateText());
                if (!manager.isProvisioned()) {
                    provision(withDesktop);
                } else if (withDesktop && !manager.isDesktopInstalled()) {
                    // A prebuilt overlay already contains the base environment.
                    provisionDesktopOnly();
                } else {
                    // Fully provisioned: bring up the API (and Desktop when
                    // requested) as soon as the container finishes loading.
                    manager.writeLaunchers();
                    autoStartServices();
                }
            } catch (Exception error) {
                Log.e(TAG, "Install failed", error);
                notifyState("Install failed: " + error.getMessage());
                notifyProgress("Install failed: " + error.getMessage());
            } finally {
                installing = false;
                notifyState(stateText());
            }
        });
    }

    /** Wrap a provisioning script so its output is also persisted.
     *
     *  The terminal session is lost when the activity is recreated, and a
     *  download that stalls on a phone otherwise leaves no evidence. The log
     *  lives next to the scripts in the app's files dir, so it survives and
     *  can be pulled with adb or shown later. `pipefail` keeps the script's
     *  exit status instead of tee's. */
    /** Desktop output goes to desktop.log (truncated per start) so a
     *  failure can show its actual last lines instead of just exit 1. */
    private static String loggedDesktopScript() {
        return "bash -o pipefail -c 'bash /g4f-scripts/start-desktop.sh"
                + " 2>&1 | tee /g4f-scripts/desktop.log'";
    }

    private static String loggedScript(String script) {
        String log = "/g4f-scripts/" + script.replace(".sh", ".log");
        return "bash -o pipefail -c 'bash /g4f-scripts/" + script
                + " 2>&1 | tee -a " + log + "'";
    }

    /** Run apt/pip provisioning inside a visible terminal session. */
    public void provision(boolean withDesktop) {
        if (manager == null || !manager.isInstalled()) return;
        provisioningError = null;
        notifyState(stateText());
        setupWithDesktop = withDesktop;
        String command = loggedScript("provision-base.sh");
        if (withDesktop) {
            command += " && " + loggedScript("provision-desktop.sh");
        }
        startSession("setup", command);
    }

    /** Desktop-only provisioning for installs that used a prebuilt base. */
    private void provisionDesktopOnly() {
        if (manager == null || !manager.isInstalled()) return;
        if (manager.isDesktopInstalled()) return;
        provisioningError = null;
        startSession("desktop-setup", loggedScript("provision-desktop.sh"));
    }

    /** Show why the desktop is missing after its setup script ended. */
    private void reportDesktopProblem(int exitCode) {
        // Exit 0 without the binaries is not a
        // failure of the script's exit status:
        // apt was a no-op over a dpkg database
        // whose files never landed. Say what is
        // missing instead of "failed (exit 0)".
        String problem = manager.desktopInstallProblem();
        String reason = exitCode == 0
                ? "incomplete (exit 0): " + problem
                : "failed (exit " + exitCode + "): " + problem;
        provisioningError = "Desktop setup " + reason +
                " — check Desktop and tap Install to retry";
        String tail = manager.provisionDesktopLogTail();
        notifyProgress(provisioningError
                + (tail.isEmpty() ? "" : ": " + tail)
                + " (log: /g4f-scripts/provision-desktop.log)");
        notifyState(provisioningError);
    }

    /** Start API and, when installed, Desktop exactly once after provisioning. */
    private void autoStartServices() {
        if (manager == null || !manager.isInstalled() || !manager.isProvisioned()) return;
        if (isProvisioningRunning()) return;
        try {
            ensureSession("api");
            if (manager.isDesktopInstalled()) {
                ensureSession("desktop");
            }
        } catch (IllegalStateException error) {
            Log.i(TAG, "Auto-start deferred: " + error.getMessage());
        }
    }

    /** Return the existing session for a label, or start it if it is missing. */
    public int ensureSession(String kind) {
        String label = sessionLabel(kind);
        synchronized (sessions) {
            for (Map.Entry<Integer, String> entry : sessionLabels.entrySet()) {
                if (label.equals(entry.getValue())) return entry.getKey();
            }
        }
        return newSession(kind);
    }

    /** "id:label,id:label" so the terminal can restore singleton tabs. */
    public String sessionList() {
        StringBuilder result = new StringBuilder();
        synchronized (sessions) {
            for (Map.Entry<Integer, String> entry : sessionLabels.entrySet()) {
                if (result.length() > 0) result.append(',');
                result.append(entry.getKey()).append(':').append(entry.getValue());
            }
        }
        return result.toString();
    }

    private static String sessionLabel(String kind) {
        if ("api".equals(kind)) return "api";
        if ("desktop".equals(kind)) return "desktop";
        if ("setup".equals(kind)) return "setup";
        return "shell";
    }

    public int newSession(String kind) {
        if (manager == null || !manager.isInstalled()) {
            throw new IllegalStateException(notInstalledMessage());
        }
        if (isProvisioningRunning()) {
            throw new IllegalStateException("Setup is still running; wait before starting a session");
        }
        servicesStopped = false;
        switch (kind == null ? "shell" : kind) {
            case "api":
                return startSession("api", ContainerManager.refreshDependenciesShell()
                        + "; bash /g4f-scripts/start-api.sh");
            case "desktop":
                return startSession("desktop", loggedDesktopScript());
            case "setup":
                setupWithDesktop = false;
                return startSession("setup", loggedScript("provision-base.sh"));
            case "shell":
            default:
                return startSession("shell", "bash -l");
        }
    }

    /** Read `sandbox-cli list` in a hidden PTY for the app store.
     *
     *  The catalog comes from the container itself, so new tools appear in the
     *  store as soon as sandbox-cli is updated. The session is deliberately not
     *  registered in `sessions`: it has no tab and is not restored on reconnect.
     *  TerminalSession posts callbacks on the main thread. */
    public void listStoreTools(final StoreListCallback callback) {
        if (manager == null || !manager.isInstalled()) {
            callback.onError(notInstalledMessage());
            return;
        }
        if (isProvisioningRunning()) {
            callback.onError("Setup is still running; wait before opening the Store");
            return;
        }
        try {
            final int id = nextSessionId.getAndIncrement();
            final ByteArrayOutputStream output = new ByteArrayOutputStream();
            TerminalSession.Callback capture = new TerminalSession.Callback() {
                @Override
                public void onData(byte[] data) {
                    output.write(data, 0, data.length);
                }

                @Override
                public void onExit(int exitCode) {
                    synchronized (captureSessions) {
                        captureSessions.remove(id);
                    }
                    if (exitCode == 0 && output.size() > 0) {
                        callback.onResult(new String(output.toByteArray(),
                                StandardCharsets.UTF_8));
                    } else {
                        callback.onError("sandbox-cli list failed (exit " + exitCode + ")");
                    }
                }
            };
            // Keep a strong reference until onExit; hold the lock across open so
            // a fast exit cannot remove the entry before it is added.
            synchronized (captureSessions) {
                captureSessions.put(id, TerminalSession.open(id,
                        manager.prootArgv("sandbox-cli list"), manager.prootEnv(),
                        200, 200, capture));
            }
        } catch (RuntimeException error) {
            Log.w(TAG, "Could not list sandbox tools", error);
            callback.onError("Could not list tools: " + error.getMessage());
        }
    }

    /** Install a store tool in a visible terminal, then leave a shell open.
     *
     *  stdin is disconnected so a failed installer cannot block on
     *  sandbox-cli's "Press Enter to close" prompt. The tool id is validated
     *  because it becomes part of a shell command. */
    public int installStoreTool(String tool) {
        if (tool == null || !SAFE_TOOL.matcher(tool).matches()) {
            throw new IllegalArgumentException("Invalid tool name");
        }
        if (manager == null || !manager.isInstalled()) {
            throw new IllegalStateException(notInstalledMessage());
        }
        if (isProvisioningRunning()) {
            throw new IllegalStateException("Setup is still running; wait before installing");
        }
        return startSession("store-" + tool,
                "sandbox-cli install " + tool + " </dev/null; exec bash -l");
    }

    /** apt update → autoremove → upgrade → autoremove → clean.
     *
     *  Runs in its own terminal so every line stays visible. g4f-go and
     *  gpt4free are not touched: both ship with the APK and are refreshed
     *  from it after every app update, so they always match. */
    static final String SYSTEM_UPDATE_SCRIPT =
            "export DEBIAN_FRONTEND=noninteractive; "
            + "step() { printf '\\n\\033[1;32m==> %s\\033[0m\\n' \"$*\"; }; "
            + "step 'apt-get update' && apt-get update "
            // Before the upgrade too: frees space first and skips upgrading
            // packages that are no longer needed.
            + "&& step 'apt-get autoremove' && apt-get -y autoremove --purge "
            + "&& step 'apt-get upgrade' && apt-get -y -o Dpkg::Options::=--force-confold upgrade "
            + "&& step 'apt-get autoremove' && apt-get -y autoremove --purge "
            + "&& step 'apt-get clean' && apt-get clean; "
            + "status=$?; "
            + "if [ $status -eq 0 ]; then step 'System is up to date'; "
            + "else printf '\\n\\033[1;31mUpdate failed (exit %s)\\033[0m\\n' $status; fi";

    public int updateSystem() {
        if (manager == null || !manager.isInstalled()) {
            throw new IllegalStateException(notInstalledMessage());
        }
        if (isProvisioningRunning()) {
            throw new IllegalStateException("Setup is still running; wait before updating");
        }
        return startSession("system-update",
                "{ " + SYSTEM_UPDATE_SCRIPT + "; } </dev/null; exec bash -l");
    }

    /** Open a shell with a /g4f-bin command ready at the prompt.
     *
     *  The command is written but not submitted: the user can add arguments
     *  and press Enter. Only a bare filename is accepted, so a name read from
     *  the container catalog cannot inject shell syntax. */
    public int openBinCommand(String command) {
        if (command == null || !SAFE_BIN.matcher(command).matches()) {
            throw new IllegalArgumentException("Invalid command name");
        }
        if (manager == null || !manager.isInstalled()) {
            throw new IllegalStateException(notInstalledMessage());
        }
        if (isProvisioningRunning()) {
            throw new IllegalStateException("Setup is still running; wait before using a command");
        }
        int id = startSession("bin-" + command, "exec bash -l");
        writeBytes(id, (command + " ").getBytes(StandardCharsets.UTF_8));
        return id;
    }

    private int startSession(String label, String shellCommand) {
        final int id = nextSessionId.getAndIncrement();
        final String[] argv = manager.prootArgv(shellCommand);
        final String[] env = manager.prootEnv();
        TerminalSession session = TerminalSession.open(id, argv, env, 80, 24,
                new TerminalSession.Callback() {
                    // Shown in the log when a setup fails: PRoot's own errors
                    // come before any script writes its log file.
                    private String lastOutput = "";

                    @Override
                    public void onData(byte[] data) {
                        if (label.endsWith("setup")) {
                            String output = lastOutput
                                    + new String(data, StandardCharsets.UTF_8);
                            lastOutput = output.substring(
                                    Math.max(0, output.length() - 2000));
                        }
                        for (Listener listener : snapshotListeners()) {
                            listener.onTerminalData(id, data);
                        }
                    }

                    @Override
                    public void onExit(int exitCode) {
                        synchronized (sessions) {
                            sessions.remove(id);
                            sessionLabels.remove(id);
                        }
                        boolean stopped;
                        synchronized (stoppedSessions) {
                            stopped = stoppedSessions.remove(id);
                        }
                        notifySessionsChanged();
                        String message = stopped
                                ? label + " stopped"
                                : label + " exited with code " + exitCode;
                        if (!stopped && exitCode != 0 && "desktop".equals(label)
                                && manager != null) {
                            String tail = manager.desktopLogTail();
                            if (!tail.isEmpty()) message += ": " + tail;
                            provisioningError = message;
                        }
                        Log.i(TAG, message);
                        if (exitCode != 0 && !lastOutput.isEmpty()) {
                            Log.w(TAG, "Last output of " + label + ":\n" + lastOutput);
                        }
                        notifyProgress(message);
                        // A failed setup must not leave the UI saying
                        // "Provisioning…" forever. Show a retry hint instead.
                        if ("setup".equals(label) && manager != null) {
                            if (manager.isProvisioned()) {
                                provisioningError = null;
                                try {
                                    manager.writeLaunchers();
                                } catch (Exception error) {
                                    Log.w(TAG, "Could not refresh launchers", error);
                                }
                                autoStartServices();
                                // "setup" also runs the desktop script when
                                // there is no prebuilt base. The API works
                                // then, but the missing desktop was silent.
                                if (setupWithDesktop && !manager.isDesktopInstalled()) {
                                    reportDesktopProblem(exitCode);
                                }
                            } else {
                                String reason = exitCode == 0
                                        ? "incomplete (exit 0)"
                                        : "failed (exit " + exitCode + ")";
                                provisioningError = "Provisioning " + reason + " — tap Install to retry";
                                notifyProgress(provisioningError
                                        + " (log: /g4f-scripts/provision-base.log)");
                                notifyState(provisioningError);
                            }
                        } else if ("desktop-setup".equals(label) && manager != null) {
                            if (manager.isDesktopInstalled()) {
                                provisioningError = null;
                                try {
                                    manager.writeLaunchers();
                                    manager.installNovncAssets();
                                } catch (Exception error) {
                                    Log.w(TAG, "Could not refresh desktop", error);
                                }
                                autoStartServices();
                            } else {
                                reportDesktopProblem(exitCode);
                            }
                        }
                        // Refresh after every setup/desktop-setup exit. A
                        // successful base provision used to leave the old
                        // "Provisioning gpt4free…" status on screen forever,
                        // which invited a second Install tap that reset it.
                        notifyState(stateText());
                        for (Listener listener : snapshotListeners()) {
                            listener.onTerminalExit(id, exitCode, stopped);
                        }
                    }
                });
        synchronized (sessions) {
            sessions.put(id, session);
            sessionLabels.put(id, label);
        }
        notifySessionsChanged();
        return id;
    }

    /** Write already-decoded keystrokes from the native terminal view. */
    public void writeBytes(int sessionId, byte[] data) {
        if (data == null || data.length == 0) return;
        TerminalSession session = findSession(sessionId);
        if (session != null) session.write(data);
    }

    public void resize(int sessionId, int cols, int rows) {
        TerminalSession session = findSession(sessionId);
        if (session != null) session.resize(cols, rows);
    }

    public void close(int sessionId) {
        if ("setup".equals(sessionLabels.get(sessionId))) {
            notifyProgress("Setup is still running; it cannot be closed");
            return;
        }
        TerminalSession session;
        synchronized (sessions) {
            session = sessions.remove(sessionId);
            sessionLabels.remove(sessionId);
        }
        if (session != null) {
            synchronized (stoppedSessions) {
                stoppedSessions.add(sessionId);
            }
            session.close();
            synchronized (sessions) {
                servicesStopped = sessions.isEmpty();
            }
            notifySessionsChanged();
            notifyState(stateText());
        }
    }

    public void closeAllSessions() {
        synchronized (sessions) {
            for (Integer id : new ArrayList<>(sessions.keySet())) {
                if ("setup".equals(sessionLabels.get(id))) continue;
                TerminalSession session = sessions.remove(id);
                sessionLabels.remove(id);
                if (session != null) {
                    synchronized (stoppedSessions) {
                        stoppedSessions.add(id);
                    }
                    session.close();
                }
            }
        }
        synchronized (sessions) {
            servicesStopped = sessions.isEmpty();
        }
        notifySessionsChanged();
        notifyProgress(servicesStopped ? "Container stopped" : "Service sessions stopped");
        notifyState(stateText());
    }

    private boolean isSetupRunning() {
        synchronized (sessions) {
            return sessionLabels.containsValue("setup");
        }
    }

    private boolean isProvisioningRunning() {
        if (updatingAppFiles) return true;
        synchronized (sessions) {
            return sessionLabels.containsValue("setup")
                    || sessionLabels.containsValue("desktop-setup");
        }
    }

    @Nullable
    private TerminalSession findSession(int sessionId) {
        synchronized (sessions) {
            return sessions.get(sessionId);
        }
    }

    private List<Listener> snapshotListeners() {
        synchronized (listeners) {
            return new ArrayList<>(listeners);
        }
    }

    private void notifyProgress(String message) {
        for (Listener listener : snapshotListeners()) listener.onProgress(message);
    }

    private void notifyState(String state) {
        for (Listener listener : snapshotListeners()) listener.onState(state);
    }

    private void notifySessionsChanged() {
        for (Listener listener : snapshotListeners()) listener.onSessionsChanged();
    }

    private Notification buildNotification(String text) {
        Intent openIntent = new Intent(this, ContainerActivity.class);
        int flags = PendingIntent.FLAG_UPDATE_CURRENT;
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) flags |= PendingIntent.FLAG_IMMUTABLE;
        PendingIntent pendingIntent = PendingIntent.getActivity(this, 0, openIntent, flags);

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            NotificationManager managerService =
                    (NotificationManager) getSystemService(Context.NOTIFICATION_SERVICE);
            if (managerService != null && managerService.getNotificationChannel(CHANNEL_ID) == null) {
                NotificationChannel channel = new NotificationChannel(
                        CHANNEL_ID, "G4F container", NotificationManager.IMPORTANCE_LOW);
                channel.setDescription("Debian container and terminal sessions");
                managerService.createNotificationChannel(channel);
            }
            return new Notification.Builder(this, CHANNEL_ID)
                    .setSmallIcon(android.R.drawable.ic_dialog_info)
                    .setContentTitle("G4F Container")
                    .setContentText(text)
                    .setContentIntent(pendingIntent)
                    .setOngoing(true)
                    .build();
        }
        return new Notification.Builder(this)
                .setSmallIcon(android.R.drawable.ic_dialog_info)
                .setContentTitle("G4F Container")
                .setContentText(text)
                .setContentIntent(pendingIntent)
                .setOngoing(true)
                .build();
    }
}
