package cola.llmapp;

// Placeholder class: an APK with code (hasCode=true) gets the app class-loader namespace that honours <uses-native-library>,
// which a code-less NativeActivity APK does not -- needed so the vendor libOpenCL.so is reachable from the app.
public final class Dummy {
    private Dummy() {}
}
