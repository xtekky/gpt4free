package dev.g4f.android;

import android.net.http.SslCertificate;
import android.net.http.SslError;
import android.os.Build;
import android.os.Bundle;
import android.util.Log;
import android.webkit.SslErrorHandler;

import androidx.webkit.ProxyConfig;
import androidx.webkit.ProxyController;
import androidx.webkit.WebViewFeature;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.security.KeyPair;
import java.security.KeyPairGenerator;
import java.security.KeyStore;
import java.security.SecureRandom;
import java.security.Signature;
import java.security.cert.Certificate;
import java.security.cert.CertificateFactory;
import java.security.cert.X509Certificate;
import java.security.spec.ECGenParameterSpec;
import java.text.SimpleDateFormat;
import java.util.Arrays;
import java.util.Date;
import java.util.Locale;
import java.util.TimeZone;
import java.util.concurrent.Executor;

import javax.net.ssl.KeyManagerFactory;
import javax.net.ssl.SSLContext;
import javax.net.ssl.SSLSocket;

/**
 * Serves the local g4f server as {@code https://g4f.local/} in the app's
 * WebViews.
 *
 * <p>WebView cannot resolve a custom hostname, and the server on
 * 127.0.0.1 speaks plain HTTP. So the WebView's proxy override (androidx
 * webkit, reverse bypass) sends only {@code g4f.local} through a tiny
 * proxy on loopback; every other host still goes direct. The proxy
 * answers {@code CONNECT g4f.local:443}, terminates TLS with a
 * self-signed certificate for g4f.local, and tunnels the decrypted
 * bytes to {@code 127.0.0.1:<port>}: a byte tunnel, so POST bodies,
 * streaming and WebSockets all work. g4f.local never goes to DNS or
 * mDNS.
 *
 * <p>The key pair is generated in memory at each start (no private key
 * in the APK or on disk). {@link #onReceivedSslError} accepts exactly
 * that certificate, for exactly that host, and cancels every other
 * certificate error.
 *
 * <p>Two servers can stand behind g4f.local: the container's g4f API
 * ({@link #CONTAINER_PORT}) when it is installed and healthy, else the
 * app's own Python server. A cached health probe picks the upstream for
 * each new connection, so the chat, the container tabs and their storage
 * (login, cake credits) share one origin and fall back to the app's
 * server whenever the container's fails.
 *
 * <p>Without the reverse-bypass proxy feature (old WebView), nothing
 * changes: {@link #isActive()} stays false and the app keeps using
 * {@code http://127.0.0.1:<port>}.
 */
public final class LocalOrigin {
    public static final String HOST = "g4f.local";
    private static final String TAG = "g4f-local-origin";

    private static volatile boolean active;
    private static volatile byte[] certDer;
    private static java.security.PrivateKey privateKey;
    private static SSLContext clientContext;
    private static SSLContext sslContext;
    private static ServerSocket proxySocket;
    private static int targetPort;
    /** The container's g4f API (catalog.json api_port). */
    public static final int CONTAINER_PORT = 1337;
    private static final long HEALTHY_TTL_MS = 10_000;
    private static final long UNHEALTHY_TTL_MS = 3_000;
    private static final Object probeLock = new Object();
    private static volatile boolean containerHealthy;
    private static volatile long probedAt;

    private LocalOrigin() {}

    /** True once the proxy override is in place. */
    public static boolean isActive() {
        return active;
    }

    /** Probe the container again on the next connection (after it was
     *  started, so a page opened right away does not use a stale result). */
    public static void invalidateUpstream() {
        probedAt = 0;
    }

    /** True while the container's g4f API answers its version endpoint. */
    static boolean containerHealthy() {
        long now = System.currentTimeMillis();
        synchronized (probeLock) {
            long ttl = containerHealthy ? HEALTHY_TTL_MS : UNHEALTHY_TTL_MS;
            if (probedAt != 0 && now - probedAt < ttl) return containerHealthy;
            boolean healthy = false;
            java.net.HttpURLConnection c = null;
            try {
                c = (java.net.HttpURLConnection) new java.net.URL("http://127.0.0.1:"
                        + CONTAINER_PORT + "/backend-api/v2/version").openConnection();
                c.setConnectTimeout(300);
                c.setReadTimeout(2000);
                healthy = c.getResponseCode() == 200;
            } catch (IOException e) {
                healthy = false;
            } finally {
                if (c != null) c.disconnect();
            }
            if (healthy != containerHealthy) {
                Log.i(TAG, "https://" + HOST + " -> " + (healthy
                        ? "container API on 127.0.0.1:" + CONTAINER_PORT
                        : "app server on 127.0.0.1:" + targetPort));
            }
            containerHealthy = healthy;
            probedAt = System.currentTimeMillis();
            return healthy;
        }
    }

    /** Base URL of the local server, without trailing slash. The app's
     *  server speaks only TLS, so without the proxy override it is
     *  https://127.0.0.1 (the certificate also names 127.0.0.1). */
    public static String baseUrl(int port) {
        return active ? "https://" + HOST : "https://127.0.0.1:" + port;
    }

    /**
     * Write the g4f.local certificate and its key as PEM files into
     * {@code dir} (app-private storage) for the app's Python server, which
     * then serves TLS itself: the app opens no plain-HTTP port. Returns
     * {cert, key}.
     */
    public static synchronized java.io.File[] writeServerCertificate(java.io.File dir) throws Exception {
        if (certDer == null) createCertificate();
        dir.mkdirs();
        java.io.File cert = new java.io.File(dir, "g4f-local.crt");
        java.io.File key = new java.io.File(dir, "g4f-local.key");
        writePem(key, "PRIVATE KEY", privateKey.getEncoded());
        key.setReadable(false, false);
        key.setReadable(true, true);
        writePem(cert, "CERTIFICATE", certDer);
        return new java.io.File[] {cert, key};
    }

    private static void writePem(java.io.File file, String type, byte[] der) throws IOException {
        String body = android.util.Base64.encodeToString(der, android.util.Base64.NO_WRAP);
        StringBuilder pem = new StringBuilder("-----BEGIN " + type + "-----\n");
        for (int i = 0; i < body.length(); i += 64) {
            pem.append(body, i, Math.min(body.length(), i + 64)).append('\n');
        }
        pem.append("-----END ").append(type).append("-----\n");
        try (java.io.FileOutputStream out = new java.io.FileOutputStream(file)) {
            out.write(pem.toString().getBytes(StandardCharsets.US_ASCII));
        }
    }

    /** TLS client context that trusts exactly our own certificate: used to
     *  reach the app's server (tunnel and readiness probe) on 127.0.0.1. */
    public static synchronized SSLContext loopbackClientContext() throws Exception {
        if (clientContext != null) return clientContext;
        if (certDer == null) createCertificate();
        final byte[] expected = certDer;
        javax.net.ssl.X509TrustManager pinned = new javax.net.ssl.X509TrustManager() {
            @Override
            public void checkClientTrusted(X509Certificate[] chain, String authType)
                    throws java.security.cert.CertificateException {
                throw new java.security.cert.CertificateException("server only");
            }

            @Override
            public void checkServerTrusted(X509Certificate[] chain, String authType)
                    throws java.security.cert.CertificateException {
                if (chain == null || chain.length == 0
                        || !Arrays.equals(expected, chain[0].getEncoded())) {
                    throw new java.security.cert.CertificateException("not the g4f.local certificate");
                }
            }

            @Override
            public X509Certificate[] getAcceptedIssuers() {
                return new X509Certificate[0];
            }
        };
        SSLContext ctx = SSLContext.getInstance("TLS");
        ctx.init(null, new javax.net.ssl.TrustManager[] {pinned}, new SecureRandom());
        clientContext = ctx;
        return ctx;
    }

    /** HTTPS connection to the app's own server, pinned to our certificate. */
    public static java.net.HttpURLConnection openLoopback(String url) throws Exception {
        javax.net.ssl.HttpsURLConnection c =
                (javax.net.ssl.HttpsURLConnection) new java.net.URL(url).openConnection();
        c.setSSLSocketFactory(loopbackClientContext().getSocketFactory());
        // The pinned certificate is the identity check; it names g4f.local
        // and 127.0.0.1.
        c.setHostnameVerifier((host, session) -> "127.0.0.1".equals(host) || HOST.equals(host));
        return c;
    }

    /**
     * Start the proxy and set the WebView proxy override. {@code onDone}
     * runs on {@code executor} either way (also when unsupported or on
     * error, with {@link #isActive()} false).
     */
    public static synchronized void start(int port, Executor executor, Runnable onDone) {
        if (active) {
            executor.execute(onDone);
            return;
        }
        if (!WebViewFeature.isFeatureSupported(WebViewFeature.PROXY_OVERRIDE)
                || !WebViewFeature.isFeatureSupported(
                        WebViewFeature.PROXY_OVERRIDE_REVERSE_BYPASS)) {
            Log.i(TAG, "WebView proxy override unavailable; staying on http://127.0.0.1");
            executor.execute(onDone);
            return;
        }
        try {
            targetPort = port;
            if (certDer == null) createCertificate();
            proxySocket = new ServerSocket();
            proxySocket.bind(new InetSocketAddress(InetAddress.getByName("127.0.0.1"), 0), 64);
            Thread acceptor = new Thread(LocalOrigin::acceptLoop, "g4f-local-proxy");
            acceptor.setDaemon(true);
            acceptor.start();
            ProxyConfig config = new ProxyConfig.Builder()
                    .addProxyRule("127.0.0.1:" + proxySocket.getLocalPort())
                    // Reverse bypass: the bypass list is the set of hosts
                    // that DO use the proxy; everything else is direct.
                    .addBypassRule(HOST)
                    .setReverseBypassEnabled(true)
                    .build();
            ProxyController.getInstance().setProxyOverride(config, executor, () -> {
                active = true;
                Log.i(TAG, "https://" + HOST + " -> 127.0.0.1:" + port
                        + " via proxy port " + proxySocket.getLocalPort());
                onDone.run();
            });
        } catch (Exception e) {
            Log.w(TAG, "local origin disabled: " + e);
            active = false;
            executor.execute(onDone);
        }
    }

    /**
     * For a WebViewClient: proceed only for our own certificate on
     * g4f.local. Returns true when it handled (proceeded) the error;
     * otherwise cancels and returns false.
     */
    public static boolean onReceivedSslError(SslErrorHandler handler, SslError error) {
        byte[] expected = certDer;
        String url = error.getUrl();
        boolean ourHost = false;
        if (url != null) {
            try {
                String host = android.net.Uri.parse(url).getHost();
                ourHost = HOST.equalsIgnoreCase(host) || "127.0.0.1".equals(host);
            } catch (Exception ignored) {
                ourHost = false;
            }
        }
        byte[] got = ourHost && expected != null ? certificateDer(error.getCertificate()) : null;
        if (got != null && Arrays.equals(expected, got)) {
            handler.proceed();
            return true;
        }
        handler.cancel();
        return false;
    }

    private static byte[] certificateDer(SslCertificate certificate) {
        if (certificate == null) {
            return null;
        }
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                X509Certificate x509 = certificate.getX509Certificate();
                return x509 != null ? x509.getEncoded() : null;
            }
            // API < 29: the DER bytes are in the saved state.
            Bundle state = SslCertificate.saveState(certificate);
            return state != null ? state.getByteArray("x509-certificate") : null;
        } catch (Exception e) {
            return null;
        }
    }

    // ------------------------------------------------------------ proxy

    private static void acceptLoop() {
        while (true) {
            Socket client;
            try {
                client = proxySocket.accept();
            } catch (IOException e) {
                Log.w(TAG, "proxy stopped: " + e);
                return;
            }
            Thread t = new Thread(() -> handle(client), "g4f-local-conn");
            t.setDaemon(true);
            t.start();
        }
    }

    private static void handle(Socket client) {
        try {
            client.setSoTimeout(30000);
            InputStream in = client.getInputStream();
            String head = readHead(in);
            client.setSoTimeout(0);
            if (head == null) {
                client.close();
                return;
            }
            String[] parts = head.split("\r\n", 2)[0].split(" ");
            if (parts.length < 2) {
                reply(client, "400 Bad Request");
                return;
            }
            String method = parts[0];
            String target = parts[1];
            if ("CONNECT".equalsIgnoreCase(method)) {
                String host = target.contains(":")
                        ? target.substring(0, target.lastIndexOf(':')) : target;
                if (!HOST.equalsIgnoreCase(host)) {
                    reply(client, "403 Forbidden");
                    return;
                }
                OutputStream out = client.getOutputStream();
                out.write("HTTP/1.1 200 Connection Established\r\n\r\n"
                        .getBytes(StandardCharsets.US_ASCII));
                out.flush();
                SSLSocket tls = (SSLSocket) sslContext.getSocketFactory()
                        .createSocket(client, "127.0.0.1", client.getPort(), true);
                tls.setUseClientMode(false);
                tls.startHandshake();
                tunnel(tls);
                return;
            }
            // Plain http://g4f.local/... : send the page to https.
            String path = target;
            int scheme = target.indexOf("://");
            if (scheme >= 0) {
                int slash = target.indexOf('/', scheme + 3);
                path = slash >= 0 ? target.substring(slash) : "/";
            }
            String response = "HTTP/1.1 301 Moved Permanently\r\nLocation: https://" + HOST
                    + path + "\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            client.getOutputStream().write(response.getBytes(StandardCharsets.US_ASCII));
            client.close();
        } catch (Exception e) {
            closeQuietly(client);
        }
    }

    /** Pipe the decrypted TLS stream to the plain local server and back:
     *  the container's API while it is healthy, else the app's server. */
    private static void tunnel(Socket tls) {
        Socket upstream = null;
        int[] ports = containerHealthy() && targetPort != CONTAINER_PORT
                ? new int[] {CONTAINER_PORT, targetPort} : new int[] {targetPort};
        for (int port : ports) {
            Socket candidate = new Socket();
            try {
                candidate.connect(new InetSocketAddress(InetAddress.getByName("127.0.0.1"), port), 5000);
                candidate.setTcpNoDelay(true);
                if (port == targetPort) {
                    // The app's own server speaks only TLS (pinned to our
                    // certificate); the container's API is plain HTTP.
                    SSLSocket secure = (SSLSocket) loopbackClientContext().getSocketFactory()
                            .createSocket(candidate, "127.0.0.1", port, true);
                    secure.setUseClientMode(true);
                    secure.startHandshake();
                    candidate = secure;
                }
                upstream = candidate;
                break;
            } catch (Exception e) {
                closeQuietly(candidate);
                if (port == CONTAINER_PORT) invalidateUpstream();
            }
        }
        if (upstream == null) {
            closeQuietly(tls);
            return;
        }
        final Socket server = upstream;
        Thread back = new Thread(() -> pipe(server, tls), "g4f-local-down");
        back.setDaemon(true);
        back.start();
        pipe(tls, server);
    }

    private static void pipe(Socket from, Socket to) {
        byte[] buf = new byte[32768];
        try {
            InputStream in = from.getInputStream();
            OutputStream out = to.getOutputStream();
            int n;
            while ((n = in.read(buf)) >= 0) {
                out.write(buf, 0, n);
                out.flush();
            }
        } catch (IOException ignored) {
            // connection closed on either side
        } finally {
            closeQuietly(from);
            closeQuietly(to);
        }
    }

    /** Read a request head (up to the blank line) byte by byte. */
    private static String readHead(InputStream in) throws IOException {
        ByteArrayOutputStream buf = new ByteArrayOutputStream();
        int state = 0;
        while (buf.size() < 16384) {
            int b = in.read();
            if (b < 0) {
                return null;
            }
            buf.write(b);
            state = (b == '\r' && (state == 0 || state == 2)) ? state + 1
                    : (b == '\n' && (state == 1 || state == 3)) ? state + 1 : 0;
            if (state == 4) {
                return buf.toString("ISO-8859-1");
            }
        }
        return null;
    }

    private static void reply(Socket client, String status) throws IOException {
        client.getOutputStream().write(("HTTP/1.1 " + status
                + "\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                .getBytes(StandardCharsets.US_ASCII));
        client.close();
    }

    private static void closeQuietly(Socket s) {
        try {
            s.close();
        } catch (IOException ignored) {
            // already closed
        }
    }

    // ------------------------------------------------------ certificate

    /** Self-signed EC P-256 certificate for g4f.local (SAN), in memory. */
    private static void createCertificate() throws Exception {
        KeyPairGenerator kpg = KeyPairGenerator.getInstance("EC");
        kpg.initialize(new ECGenParameterSpec("secp256r1"), new SecureRandom());
        KeyPair kp = kpg.generateKeyPair();

        byte[] ecdsaSha256 = der(0x30, der(0x06, new byte[]{
                0x2A, (byte) 0x86, 0x48, (byte) 0xCE, 0x3D, 0x04, 0x03, 0x02}));
        byte[] name = der(0x30, der(0x31, der(0x30, cat(
                der(0x06, new byte[]{0x55, 0x04, 0x03}),
                der(0x0C, HOST.getBytes(StandardCharsets.US_ASCII))))));
        byte[] serial = new byte[16];
        new SecureRandom().nextBytes(serial);
        serial[0] &= 0x7F;
        serial[0] |= 0x01;  // positive, no leading zero byte needed
        long now = System.currentTimeMillis();
        byte[] validity = der(0x30, cat(
                utcTime(new Date(now - 24L * 3600 * 1000)),
                utcTime(new Date(now + 365L * 24 * 3600 * 1000))));
        byte[] san = der(0x30, cat(
                der(0x06, new byte[]{0x55, 0x1D, 0x11}),
                der(0x04, der(0x30, cat(
                        der(0x82, HOST.getBytes(StandardCharsets.US_ASCII)),
                        der(0x87, new byte[]{127, 0, 0, 1}))))));
        byte[] extKeyUsage = der(0x30, cat(
                der(0x06, new byte[]{0x55, 0x1D, 0x25}),
                der(0x04, der(0x30, der(0x06, new byte[]{
                        0x2B, 0x06, 0x01, 0x05, 0x05, 0x07, 0x03, 0x01})))));
        byte[] extensions = der(0xA3, der(0x30, cat(san, extKeyUsage)));
        byte[] tbs = der(0x30, cat(
                der(0xA0, der(0x02, new byte[]{0x02})),
                der(0x02, serial),
                ecdsaSha256,
                name,
                validity,
                name,
                kp.getPublic().getEncoded(),
                extensions));
        Signature signer = Signature.getInstance("SHA256withECDSA");
        signer.initSign(kp.getPrivate());
        signer.update(tbs);
        byte[] sig = signer.sign();
        byte[] certBytes = der(0x30, cat(tbs, ecdsaSha256, der(0x03, cat(new byte[]{0}, sig))));
        X509Certificate cert = (X509Certificate) CertificateFactory.getInstance("X.509")
                .generateCertificate(new ByteArrayInputStream(certBytes));

        char[] password = new char[0];
        KeyStore ks = KeyStore.getInstance(KeyStore.getDefaultType());
        ks.load(null, null);
        ks.setKeyEntry("g4f-local", kp.getPrivate(), password, new Certificate[]{cert});
        KeyManagerFactory kmf = KeyManagerFactory.getInstance(KeyManagerFactory.getDefaultAlgorithm());
        kmf.init(ks, password);
        SSLContext ctx = SSLContext.getInstance("TLS");
        ctx.init(kmf.getKeyManagers(), null, new SecureRandom());
        sslContext = ctx;
        privateKey = kp.getPrivate();
        certDer = cert.getEncoded();
    }

    private static byte[] utcTime(Date date) {
        SimpleDateFormat f = new SimpleDateFormat("yyMMddHHmmss'Z'", Locale.US);
        f.setTimeZone(TimeZone.getTimeZone("UTC"));
        return der(0x17, f.format(date).getBytes(StandardCharsets.US_ASCII));
    }

    private static byte[] der(int tag, byte[] content) {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        out.write(tag);
        int len = content.length;
        if (len < 0x80) {
            out.write(len);
        } else if (len < 0x100) {
            out.write(0x81);
            out.write(len);
        } else if (len < 0x10000) {
            out.write(0x82);
            out.write(len >> 8);
            out.write(len & 0xFF);
        } else {
            out.write(0x83);
            out.write(len >> 16);
            out.write((len >> 8) & 0xFF);
            out.write(len & 0xFF);
        }
        out.write(content, 0, len);
        return out.toByteArray();
    }

    private static byte[] cat(byte[]... parts) {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        for (byte[] p : parts) {
            out.write(p, 0, p.length);
        }
        return out.toByteArray();
    }
}
