package cola.llmapp;

import android.app.Activity;
import android.content.Context;
import android.content.Intent;
import android.graphics.Color;
import android.graphics.Typeface;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.view.Gravity;
import android.view.inputmethod.InputMethodManager;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import java.io.File;
import java.io.FileOutputStream;
import java.io.RandomAccessFile;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;

// Demo chat screen: type a prompt, send it, and watch the answer stream in while the model's weights stream from flash.
// Send writes <files>/prompt_demo.txt, starts the foreground service (so decoding goes on in other apps) and the harness
// worker of app.cpp, which reads <files>/config.txt as for the experiments; that config must set
// LLAMA_STREAM_TEXT=@stream.txt and LLAMA_ROUND_LOG=1 and pass @prompt_demo.txt as the prompt argument.
public class ChatActivity extends Activity {
    static { System.loadLibrary("llmapp"); }
    static native void nativeStart(String filesDir);

    private final Handler ui = new Handler(Looper.getMainLooper());
    private TextView answer, status;
    private ScrollView scroll;
    private File files;
    private long logPos = 0;
    private boolean started = false, done = false;
    private final ArrayList<long[]> rounds = new ArrayList<>();   // {wall_ms, tokens}

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        files = getFilesDir();
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(Color.rgb(18, 18, 20));
        root.setPadding(48, 36, 48, 36);

        TextView title = text(26, Color.WHITE, "LLM Chat");
        title.setTypeface(Typeface.DEFAULT_BOLD);
        title.setGravity(Gravity.CENTER_HORIZONTAL);
        root.addView(title);

        scroll = new ScrollView(this);
        answer = text(19, Color.rgb(230, 230, 235), "");
        answer.setLineSpacing(6, 1.0f);
        answer.setPadding(0, 24, 0, 24);
        scroll.addView(answer);
        root.addView(scroll, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

        status = text(16, Color.rgb(120, 200, 140), "Ready");
        status.setPadding(0, 8, 0, 16);
        root.addView(status);

        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.CENTER_VERTICAL);
        final EditText input = new EditText(this);
        input.setHint("Ask anything");
        input.setTextColor(Color.WHITE);
        input.setHintTextColor(Color.rgb(110, 110, 120));
        input.setTextSize(19);
        row.addView(input, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        Button send = new Button(this);
        send.setText("Send");
        row.addView(send);
        root.addView(row);
        setContentView(root);

        send.setOnClickListener(new android.view.View.OnClickListener() { @Override public void onClick(android.view.View v) {
            String p = input.getText().toString().trim();
            if (started || p.isEmpty()) return;
            started = true;
            try (FileOutputStream o = new FileOutputStream(new File(files, "prompt_demo.txt"))) {
                o.write(p.getBytes(StandardCharsets.UTF_8));
            } catch (Exception e) { status.setText("cannot write prompt: " + e); started = false; return; }
            new File(files, "stream.txt").delete();
            logPos = new File(files, "run.log").length();
            ((InputMethodManager) getSystemService(Context.INPUT_METHOD_SERVICE)).hideSoftInputFromWindow(input.getWindowToken(), 0);
            input.setText("");
            answer.setText("You: " + p + "\n\n");
            status.setText("Loading the model");
            startForegroundService(new Intent(ChatActivity.this, LlmService.class));
            nativeStart(files.getAbsolutePath());
            ui.post(poll);
        } });
    }

    private TextView text(float sp, int color, String s) {
        TextView t = new TextView(this);
        t.setTextSize(sp);
        t.setTextColor(color);
        t.setText(s);
        return t;
    }

    private final Runnable poll = new Runnable() {
        @Override
        public void run() {
            readLog();
            // plain text for the screen: drop markdown emphasis, heading marks and rules
            String a = read(new File(files, "stream.txt")).replace("**", "")
                    .replaceAll("(?m)^#{1,6} ", "").replaceAll("(?m)^-{3,}\\s*$", "").replaceAll("\n{3,}", "\n\n");
            String head = answer.getText().toString();
            int cut = head.indexOf("\n\n");
            answer.setText((cut >= 0 ? head.substring(0, cut + 2) : head) + a);
            scroll.post(new Runnable() { @Override public void run() { scroll.fullScroll(ScrollView.FOCUS_DOWN); } });
            if (!rounds.isEmpty()) {
                status.setText(done ? "Done" : "Generating");
            }
            if (!done) ui.postDelayed(this, 250);
        }
    };

    private void readLog() {
        File f = new File(files, "run.log");
        try (RandomAccessFile r = new RandomAccessFile(f, "r")) {
            if (r.length() <= logPos) return;
            r.seek(logPos);
            String line;
            while ((line = r.readLine()) != null) {
                if (line.startsWith("RND wall_ms=")) {
                    long w = Long.parseLong(line.substring(12, line.indexOf(' ', 12)));
                    long t = Long.parseLong(line.substring(line.indexOf("tok=") + 4).trim());
                    rounds.add(new long[] {w, t});
                } else if (line.startsWith("DFTree")) {
                    done = true;
                }
            }
            logPos = r.getFilePointer();
        } catch (Exception ignored) { }
    }

    private static String read(File f) {
        try (RandomAccessFile r = new RandomAccessFile(f, "r")) {
            byte[] b = new byte[(int) r.length()];
            r.readFully(b);
            return new String(b, StandardCharsets.UTF_8);
        } catch (Exception e) { return ""; }
    }
}
