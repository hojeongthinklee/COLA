package cola.llmapp;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.Service;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.os.IBinder;
import android.util.Log;

// Foreground service (2026-10-20): keeps the LLM process user-visible ("generating" notification) so it is not cached and not
// frozen while the user is in other apps -- the standard Android way to keep background work running. It does no work itself;
// decoding stays on the native thread started by the activity. Started by LlmActivity when <files>/fgs exists.
public class LlmService extends Service {
    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        NotificationManager nm = getSystemService(NotificationManager.class);
        nm.createNotificationChannel(new NotificationChannel("llm", "LLM", NotificationManager.IMPORTANCE_LOW));
        Notification n = new Notification.Builder(this, "llm")
                .setContentTitle("LLM")
                .setContentText("Generating a response")
                .setSmallIcon(android.R.drawable.stat_notify_sync)
                .setOngoing(true)
                .build();
        startForeground(1, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE);
        Log.i("LLMAPP_FGS", "foreground service started");
        return START_STICKY;
    }

    @Override
    public IBinder onBind(Intent intent) { return null; }
}
