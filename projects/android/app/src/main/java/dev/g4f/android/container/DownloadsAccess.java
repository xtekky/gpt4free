package dev.g4f.android.container;

import android.Manifest;
import android.app.Activity;
import android.content.ActivityNotFoundException;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.net.Uri;
import android.os.Build;
import android.os.Environment;
import android.provider.Settings;

import java.io.File;

/** The phone's Download folder inside the container.
 *
 *  Since Android 11 other apps' downloads are only readable with "All files
 *  access". That covers the whole shared storage, so ContainerManager binds
 *  nothing but this folder: programs in the container never see the rest. */
final class DownloadsAccess {

    /** Where the container finds it; also linked as /root/Downloads. */
    static final String CONTAINER_PATH = "/sdcard/Download";

    private DownloadsAccess() { }

    static File folder() {
        return Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS);
    }

    static boolean granted(Context context) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            return Environment.isExternalStorageManager();
        }
        return context.checkSelfPermission(Manifest.permission.WRITE_EXTERNAL_STORAGE)
                == PackageManager.PERMISSION_GRANTED;
    }

    static void request(Activity activity, int requestCode) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) {
            activity.requestPermissions(new String[] {
                    Manifest.permission.READ_EXTERNAL_STORAGE,
                    Manifest.permission.WRITE_EXTERNAL_STORAGE }, requestCode);
            return;
        }
        try {
            activity.startActivityForResult(new Intent(
                    Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION,
                    Uri.parse("package:" + activity.getPackageName())), requestCode);
        } catch (ActivityNotFoundException missing) {
            // Some vendors only have the list of all apps.
            activity.startActivityForResult(new Intent(
                    Settings.ACTION_MANAGE_ALL_FILES_ACCESS_PERMISSION), requestCode);
        }
    }
}
