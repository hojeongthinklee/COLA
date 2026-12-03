package cola.llmapp;

import android.app.ActivityManager;
import android.app.NativeActivity;
import android.os.Bundle;
import android.util.Log;

// NativeActivity that forwards Android's memory callbacks to the native side (2026-10-20). Every onTrimMemory level and
// onLowMemory is logged (tag LLMAPP_TRIM) and counted in native code; the harness reacts mzCache-style (LLAMA_TRIM_STEP).
// At start it also logs what the public ActivityManager memory API reports (tag LLMAPP_PROBE).
public class LlmActivity extends NativeActivity {
    // NativeActivity dlopens the library outside this class loader, so JNI lookups from Java would fail without this.
    static { System.loadLibrary("llmapp"); }
    static native void nativeTrim(int level);

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        ActivityManager am = (ActivityManager) getSystemService(ACTIVITY_SERVICE);
        ActivityManager.MemoryInfo mi = new ActivityManager.MemoryInfo();
        am.getMemoryInfo(mi);
        ActivityManager.RunningAppProcessInfo me = new ActivityManager.RunningAppProcessInfo();
        ActivityManager.getMyMemoryState(me);
        Log.i("LLMAPP_PROBE", "MemoryInfo availMem_mb=" + (mi.availMem >> 20) + " totalMem_mb=" + (mi.totalMem >> 20)
                + " threshold_mb=" + (mi.threshold >> 20) + " lowMemory=" + mi.lowMemory
                + " | myState importance=" + me.importance + " lastTrimLevel=" + me.lastTrimLevel
                + " | isLowRamDevice=" + am.isLowRamDevice() + " memoryClass=" + am.getMemoryClass()
                + " largeMemoryClass=" + am.getLargeMemoryClass());
        if (new java.io.File(getFilesDir(), "fgs").exists()) {
            startForegroundService(new android.content.Intent(this, LlmService.class));
            Log.i("LLMAPP_FGS", "requested foreground service");
        }
    }

    @Override
    protected void onNewIntent(android.content.Intent intent) {
        super.onNewIntent(intent);
        if (intent.hasExtra("fgs")) {
            android.content.Intent service = new android.content.Intent(this, LlmService.class);
            if (intent.getBooleanExtra("fgs", false)) startForegroundService(service);
            else stopService(service);
        }
    }

    @Override
    public void onTrimMemory(int level) {
        super.onTrimMemory(level);
        Log.i("LLMAPP_TRIM", "onTrimMemory level=" + level);
        nativeTrim(level);
    }

    @Override
    public void onLowMemory() {
        super.onLowMemory();
        Log.i("LLMAPP_TRIM", "onLowMemory");
        nativeTrim(-1);
    }
}
