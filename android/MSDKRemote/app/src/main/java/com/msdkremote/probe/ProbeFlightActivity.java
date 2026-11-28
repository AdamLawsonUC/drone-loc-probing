package com.msdkremote.probe;

import android.content.Context;
import android.content.SharedPreferences;
import android.content.res.ColorStateList;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.Drawable;
import android.media.AudioManager;
import android.media.ToneGenerator;
import android.os.Bundle;
import android.text.InputFilter;
import android.text.InputType;
import android.util.Log;
import android.view.Surface;
import android.view.SurfaceHolder;
import android.view.SurfaceView;
import android.view.View;
import android.view.WindowManager;
import android.view.inputmethod.EditorInfo;
import android.view.inputmethod.InputMethodManager;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.RadioButton;
import android.widget.RadioGroup;
import android.widget.ScrollView;
import android.widget.TextView;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.appcompat.app.AlertDialog;
import androidx.appcompat.app.AppCompatActivity;

import com.msdkremote.vla.FrameSnapshotter;

import java.io.File;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

import dji.sdk.keyvalue.key.DJIKey;
import dji.sdk.keyvalue.key.DJIKeyInfo;
import dji.sdk.keyvalue.key.FlightControllerKey;
import dji.sdk.keyvalue.key.KeyTools;
import dji.sdk.keyvalue.value.common.ComponentIndexType;
import dji.sdk.keyvalue.value.common.EmptyMsg;
import dji.v5.common.callback.CommonCallbacks;
import dji.v5.common.error.IDJIError;
import dji.v5.manager.KeyManager;
import dji.v5.manager.aircraft.virtualstick.VirtualStickManager;
import dji.v5.manager.datacenter.camera.CameraStreamManager;
import dji.v5.manager.interfaces.ICameraStreamManager;

/**
 * Screen for the drone-loc-probing flight server link.
 *
 * Enter the server address, pick the envelope (indoor, outdoor or an outdoor
 * site with obstacles), test the connection, then start. With "Model flies"
 * off the loop runs as a bench test and nothing reaches the aircraft.
 *
 * While a run is on, the setup fields make way for the task buttons: one per
 * prompt in the server's bank, plus a box for typed tasks. Pressing one gives
 * the model that task until the next press. The layout is built in code, so
 * this screen needs no layout or string resources.
 */
public class ProbeFlightActivity extends AppCompatActivity implements ProbeFlightRunner.Listener
{
    private static final String TAG = ProbeFlightActivity.class.getSimpleName();
    private static final String PREFS = "probe_flight";
    private static final String DEFAULT_SERVER = "http://wolfgang.ise.canberra.edu.au:8765";
    private static final int MAX_LOG_CHARS = 20_000;
    private static final int PROMPTS_PER_ROW = 3;
    /** Same cap as the server applies to typed tasks. */
    private static final int MAX_FREE_TEXT_CHARS = 200;
    private static final int ACTIVE_PROMPT_COLOR = Color.rgb(21, 101, 192);

    private final FrameSnapshotter snapshotter = new FrameSnapshotter();
    private ProbeFlightRunner runner = null;

    private volatile boolean emergencyLanding = false;

    private EditText editServer;
    private EditText editToken;
    private RadioButton radioIndoor;
    private RadioButton radioObstacles;
    private CheckBox checkSticks;
    /** Server, token, preset and "Model flies": shown between runs. */
    private LinearLayout setupPanel;
    /** Current task, task buttons and the typed-task box: shown during a run. */
    private LinearLayout promptPanel;
    private LinearLayout promptGrid;
    private TextView textTask;
    private EditText editFreeText;

    // The server's prompt bank and the buttons built from it, in the same order.
    private final List<FlightServerClient.Prompt> promptBank = new ArrayList<>();
    private final List<Button> promptButtons = new ArrayList<>();
    private final List<Drawable> promptBackgrounds = new ArrayList<>();
    @Nullable private ColorStateList promptTextColors = null;
    private String idlePromptLabel = "";

    // The task in force in the current run; id is empty until the first one is given.
    private String activePromptId = "";
    private String activePromptLabel = "";
    private int activePromptNumber = 0;

    /** Ceiling of the server last tested, for the advice about the drone's own height limit. */
    private volatile double lastServerCeilingM = Double.NaN;
    private Button buttonTest;
    private Button buttonStart;
    private Button buttonStop;
    private TextView textLog;
    private ScrollView scrollLog;
    private SurfaceView videoView;

    // The preview needs both the camera stream and a created surface;
    // whichever arrives last attaches the surface.
    private volatile boolean cameraAvailable = false;
    private volatile boolean surfaceReady = false;

    private final ICameraStreamManager.AvailableCameraUpdatedListener cameraListener =
            availableCameraList -> {
                boolean available = availableCameraList.contains(ComponentIndexType.LEFT_OR_MAIN);
                if (available != cameraAvailable) {
                    cameraAvailable = available;
                    runOnUiThread(() -> appendLog(available
                            ? "Camera stream available."
                            : "Camera stream lost."));
                }
                runOnUiThread(this::attachPreview);
            };

    private final SurfaceHolder.Callback surfaceCallback = new SurfaceHolder.Callback() {
        @Override
        public void surfaceCreated(@NonNull SurfaceHolder holder) { }

        @Override
        public void surfaceChanged(@NonNull SurfaceHolder holder, int format, int width, int height) {
            surfaceReady = true;
            attachPreview();
        }

        @Override
        public void surfaceDestroyed(@NonNull SurfaceHolder holder) {
            surfaceReady = false;
            CameraStreamManager.getInstance().removeCameraStreamSurface(holder.getSurface());
        }
    };

    private void attachPreview()
    {
        if (!cameraAvailable || !surfaceReady || videoView.getWidth() == 0)
            return;

        Surface surface = videoView.getHolder().getSurface();

        ICameraStreamManager manager = CameraStreamManager.getInstance();
        manager.removeCameraStreamSurface(surface);
        manager.putCameraStreamSurface(
                ComponentIndexType.LEFT_OR_MAIN,
                surface,
                videoView.getWidth(),
                videoView.getHeight(),
                ICameraStreamManager.ScaleType.CENTER_INSIDE
        );
    }

    @Override
    protected void onCreate(@Nullable Bundle savedInstanceState)
    {
        super.onCreate(savedInstanceState);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        setContentView(buildLayout());
        setTitle("Probe flight (server link)");

        SharedPreferences prefs = getSharedPreferences(PREFS, MODE_PRIVATE);
        editServer.setText(prefs.getString("server", DEFAULT_SERVER));
        editToken.setText(prefs.getString("token", ""));

        buttonTest.setOnClickListener(v -> testConnection());
        buttonStart.setOnClickListener(v -> confirmAndStart());
        buttonStop.setOnClickListener(v -> stopRun());

        setRunningUi(false);
        appendLog("1. Start the flight server on wolfgang.\n"
                + "2. Test connection.\n"
                + "3. Take off, fly into the envelope, tick 'Model flies', Start.\n"
                + "4. Give the model its tasks with the buttons that appear. It holds until the first one.\n"
                + "5. To take over: move a stick on the controller, or press Stop.");
    }

    private View buildLayout()
    {
        int pad = (int) (12 * getResources().getDisplayMetrics().density);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(pad, pad, pad, pad);

        setupPanel = new LinearLayout(this);
        setupPanel.setOrientation(LinearLayout.VERTICAL);

        editServer = new EditText(this);
        editServer.setHint("Server, e.g. " + DEFAULT_SERVER);
        editServer.setSingleLine(true);
        editServer.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);
        setupPanel.addView(editServer, matchWrap());

        editToken = new EditText(this);
        editToken.setHint("Token (FLIGHT_TOKEN on the server, blank if not set)");
        editToken.setSingleLine(true);
        editToken.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_PASSWORD);
        setupPanel.addView(editToken, matchWrap());

        // Three presets, one per line: the labels are too long to sit side by side in portrait.
        RadioGroup group = new RadioGroup(this);
        group.setOrientation(RadioGroup.VERTICAL);
        radioIndoor = new RadioButton(this);
        radioIndoor.setId(View.generateViewId());
        radioIndoor.setText("Indoor (" + describe(ProbeFlightRunner.INDOOR) + ")");
        RadioButton radioOutdoor = new RadioButton(this);
        radioOutdoor.setId(View.generateViewId());
        radioOutdoor.setText("Outdoor, open ground (" + describe(ProbeFlightRunner.OUTDOOR) + ")");
        radioObstacles = new RadioButton(this);
        radioObstacles.setId(View.generateViewId());
        radioObstacles.setText("Outdoor, obstacles (" + describe(ProbeFlightRunner.OUTDOOR_OBSTACLES)
                + ", server --floor-m)");
        group.addView(radioIndoor);
        group.addView(radioOutdoor);
        group.addView(radioObstacles);
        group.check(radioIndoor.getId());
        setupPanel.addView(group, matchWrap());

        checkSticks = new CheckBox(this);
        checkSticks.setText("Model flies the drone (off = observe only, nothing reaches the aircraft)");
        checkSticks.setChecked(false);
        setupPanel.addView(checkSticks, matchWrap());

        root.addView(setupPanel, matchWrap());

        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        buttonTest = new Button(this);
        buttonTest.setText("Test connection");
        buttonStart = new Button(this);
        buttonStart.setText("Start");
        buttonStop = new Button(this);
        buttonStop.setText("Stop (hover)");
        row.addView(buttonTest, weighted());
        row.addView(buttonStart, weighted());
        row.addView(buttonStop, weighted());
        root.addView(row, matchWrap());

        LinearLayout flightRow = new LinearLayout(this);
        flightRow.setOrientation(LinearLayout.HORIZONTAL);
        Button buttonTakeoff = new Button(this);
        buttonTakeoff.setText("Take off");
        buttonTakeoff.setOnClickListener(v -> confirmTakeoff());
        Button buttonLand = new Button(this);
        buttonLand.setText("Land");
        buttonLand.setOnClickListener(v -> land());
        flightRow.addView(buttonTakeoff, weighted());
        flightRow.addView(buttonLand, weighted());
        root.addView(flightRow, matchWrap());

        Button buttonEmergency = new Button(this);
        buttonEmergency.setText("EMERGENCY LAND");
        buttonEmergency.setTextColor(Color.WHITE);
        buttonEmergency.setBackgroundColor(Color.rgb(198, 40, 40));
        buttonEmergency.setTypeface(Typeface.DEFAULT_BOLD);
        buttonEmergency.setOnClickListener(v -> emergencyStop());
        root.addView(buttonEmergency, matchWrap());

        root.addView(buildPromptPanel(), matchWrap());

        textLog = new TextView(this);
        textLog.setTypeface(Typeface.MONOSPACE);
        textLog.setTextSize(12);
        scrollLog = new ScrollView(this);
        scrollLog.addView(textLog);
        root.addView(scrollLog, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

        videoView = new SurfaceView(this);
        videoView.getHolder().addCallback(surfaceCallback);
        root.addView(videoView, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

        return root;
    }

    /** The task area: what the model is doing now, the bank buttons (filled in later), a box for typed tasks. */
    private View buildPromptPanel()
    {
        promptPanel = new LinearLayout(this);
        promptPanel.setOrientation(LinearLayout.VERTICAL);
        promptPanel.setVisibility(View.GONE);

        textTask = new TextView(this);
        textTask.setTypeface(Typeface.DEFAULT_BOLD);
        textTask.setTextSize(14);
        promptPanel.addView(textTask, matchWrap());

        promptGrid = new LinearLayout(this);
        promptGrid.setOrientation(LinearLayout.VERTICAL);
        promptPanel.addView(promptGrid, matchWrap());

        LinearLayout textRow = new LinearLayout(this);
        textRow.setOrientation(LinearLayout.HORIZONTAL);

        editFreeText = new EditText(this);
        editFreeText.setHint("Or type a task (logged, not scored)");
        editFreeText.setSingleLine(true);
        editFreeText.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_CAP_SENTENCES);
        editFreeText.setImeOptions(EditorInfo.IME_ACTION_SEND);
        editFreeText.setFilters(new InputFilter[] { new InputFilter.LengthFilter(MAX_FREE_TEXT_CHARS) });
        editFreeText.setOnEditorActionListener((view, actionId, event) -> {
            if (actionId != EditorInfo.IME_ACTION_SEND && actionId != EditorInfo.IME_ACTION_DONE)
                return false;
            sendFreeText();
            return true;
        });

        Button buttonSendText = new Button(this);
        buttonSendText.setText("Send");
        buttonSendText.setOnClickListener(v -> sendFreeText());

        textRow.addView(editFreeText, weighted());
        textRow.addView(buttonSendText, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT));
        promptPanel.addView(textRow, matchWrap());

        return promptPanel;
    }

    private static String describe(ProbeFlightRunner.Envelope envelope)
    {
        return String.format(Locale.ENGLISH, "%.1f-%.1f m", envelope.floorM, envelope.ceilingM);
    }

    private ProbeFlightRunner.Envelope selectedPreset()
    {
        if (radioIndoor.isChecked())
            return ProbeFlightRunner.INDOOR;
        if (radioObstacles.isChecked())
            return ProbeFlightRunner.OUTDOOR_OBSTACLES;
        return ProbeFlightRunner.OUTDOOR;
    }

    private static LinearLayout.LayoutParams matchWrap()
    {
        return new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
    }

    private static LinearLayout.LayoutParams weighted()
    {
        return new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
    }

    @Override
    protected void onResume()
    {
        super.onResume();
        CameraStreamManager.getInstance().addAvailableCameraUpdatedListener(cameraListener);
        snapshotter.start();
    }

    @Override
    protected void onPause()
    {
        super.onPause();

        // Leaving the screen ends the run: hover, control back to the RC.
        stopRun();
        snapshotter.stop();

        ICameraStreamManager manager = CameraStreamManager.getInstance();
        manager.removeAvailableCameraUpdatedListener(cameraListener);
        manager.removeCameraStreamSurface(videoView.getHolder().getSurface());
    }

    @Override
    protected void onDestroy()
    {
        super.onDestroy();
        KeyManager.getInstance().cancelListen(this);
    }

    // ==================== Actions ====================

    private FlightServerClient makeClient()
    {
        String server = editServer.getText().toString().trim();
        String token = editToken.getText().toString().trim();

        getSharedPreferences(PREFS, MODE_PRIVATE).edit()
                .putString("server", server)
                .putString("token", token)
                .apply();

        return new FlightServerClient(server, token);
    }

    private void testConnection()
    {
        final FlightServerClient client = makeClient();
        appendLog("Testing " + client.getBaseUrl() + " ...");
        buttonTest.setEnabled(false);

        new Thread(() -> {
            String result;
            FlightServerClient.Health tested = null;
            try {
                FlightServerClient.Health health = client.health();
                double offset = client.clockOffsetSeconds(5);
                tested = health;
                lastServerCeilingM = health.ceilingM;
                result = String.format(Locale.ENGLISH,
                        "OK. Policy %s, session %s.\nServer envelope %.1f to %.1f m at %.2f m/s, "
                                + "fence %s, target %.1f m.\nRound trip %d ms, clock offset %+.2f s, token %s.",
                        health.model, health.session, health.floorM, health.ceilingM,
                        health.maxVerticalMps,
                        Double.isNaN(health.geofenceRadiusM) ? "none"
                                : String.format(Locale.ENGLISH, "%.0f m", health.geofenceRadiusM),
                        health.targetAltitudeM, health.rttMs, offset,
                        health.tokenRequired ? "required" : "not required");
                result += "\n" + describeBank(health);
            }
            catch (Exception e) {
                result = "FAILED: " + e.getMessage()
                        + "\nCheck the phone can reach the server (same network or VPN), the "
                        + "port, and that the server is running.";
            }

            result += "\n" + droneStatus();

            final String message = result;
            final FlightServerClient.Health health = tested;
            runOnUiThread(() -> {
                appendLog(message);
                if (health != null)
                    showPrompts(health.prompts, health.idlePrompt);
                reportAircraftHeightLimit();
                buttonTest.setEnabled(true);
            });
        }, "ProbeFlightTest").start();
    }

    /** Aircraft link and video check, for the Test connection report. Blocks up to ~3 s. */
    private String droneStatus()
    {
        Boolean connected = KeyManager.getInstance().getValue(
                KeyTools.createKey(FlightControllerKey.KeyConnection), Boolean.FALSE);
        Double altitude = KeyManager.getInstance().getValue(
                KeyTools.createKey(FlightControllerKey.KeyAltitude), 0.0);
        Integer battery = KeyManager.getInstance().getValue(
                KeyTools.createKey(FlightControllerKey.KeyBatteryPowerPercent), -1);

        String video;
        try {
            byte[] jpeg = snapshotter.captureJpeg(640, 80, 3000);
            video = (jpeg != null)
                    ? String.format(Locale.ENGLISH, "video frame OK (%d kB)", jpeg.length / 1024)
                    : "NO video frame (camera stream " + (cameraAvailable ? "available" : "not available") + ")";
        }
        catch (InterruptedException e) {
            video = "video check interrupted";
        }

        String batteryText = (battery != null && battery > 0)
                ? String.format(Locale.ENGLISH, "battery %d%% (runs end at %d%%)",
                        battery, ProbeFlightRunner.MIN_BATTERY_PERCENT)
                : "battery not reported";

        return String.format(Locale.ENGLISH, "Drone: %s, altitude %.1f m, %s, %s.",
                Boolean.TRUE.equals(connected) ? "connected" : "NOT connected",
                (altitude != null) ? altitude : 0.0, batteryText, video);
    }

    private static String describeBank(FlightServerClient.Health health)
    {
        if (health.prompts.isEmpty())
            return "Tasks: this server config has no task buttons"
                    + (health.taskCount > 0 ? " (it runs its own schedule of " + health.taskCount + ")." : ".");

        StringBuilder labels = new StringBuilder();
        for (FlightServerClient.Prompt prompt : health.prompts) {
            if (labels.length() > 0)
                labels.append(" | ");
            labels.append(prompt.label);
        }
        return "Tasks (" + health.prompts.size() + " buttons): " + labels
                + "\nHold a button down to read the exact words the model gets.";
    }

    // ==================== The drone's own height limit ====================

    private static boolean isHeightLimitKey(String identifier)
    {
        return "HeightLimit".equals(identifier) || "LimitMaxFlightHeightInMeter".equals(identifier);
    }

    /**
     * Ask the aircraft for its own maximum-height setting (Max Altitude in
     * DJI Fly) and print it. That limit is the one that still holds if this
     * app and the server both fail, so the pilot should see it before the
     * model flies. Read only: nothing on the aircraft is changed.
     *
     * The key is looked up by name at run time. If this SDK version does not
     * have it, the line says so and nothing else is affected.
     */
    private void reportAircraftHeightLimit()
    {
        try {
            for (DJIKeyInfo<?> info : FlightControllerKey.getKeyList()) {
                if (isHeightLimitKey(info.getIdentifier()) && info.isCanGet()) {
                    requestHeightLimit(info);
                    return;
                }
            }
            appendLog("Drone's own height limit: not readable from this app. Check Max Altitude in DJI Fly.");
        }
        catch (Exception e) {
            Log.w(TAG, "Height limit lookup failed", e);
            appendLog("Drone's own height limit: not readable from this app. Check Max Altitude in DJI Fly.");
        }
    }

    private <T> void requestHeightLimit(DJIKeyInfo<T> info)
    {
        KeyManager.getInstance().getValue(
                DJIKey.create(info),
                new CommonCallbacks.CompletionCallbackWithParam<T>() {
                    @Override
                    public void onSuccess(T value) {
                        runOnUiThread(() -> appendLog(describeHeightLimit(value)));
                    }

                    @Override
                    public void onFailure(@NonNull IDJIError error) {
                        runOnUiThread(() -> appendLog("Drone's own height limit: no answer ("
                                + error + "). Check Max Altitude in DJI Fly."));
                    }
                });
    }

    private String describeHeightLimit(@Nullable Object value)
    {
        if (!(value instanceof Number))
            return "Drone's own height limit: " + value + ". Check Max Altitude in DJI Fly.";

        double limit = ((Number) value).doubleValue();
        double ceiling = lastServerCeilingM;
        String line = String.format(Locale.ENGLISH, "Drone's own height limit: %.0f m.", limit);

        if (!Double.isNaN(ceiling) && limit > ceiling + 10.0)
            line += String.format(Locale.ENGLISH,
                    " That is well above this server's %.0f m ceiling: set Max Altitude in DJI Fly "
                            + "to %.0f m, so the drone stops there even if this app fails.",
                    ceiling, Math.max(20.0, ceiling + 5.0));
        return line;
    }

    // ==================== Tasks for the model ====================

    /** Build one button per prompt of the server's bank, three to a row, in the server's order. */
    private void showPrompts(List<FlightServerClient.Prompt> prompts, String idlePrompt)
    {
        promptBank.clear();
        promptBank.addAll(prompts);
        promptButtons.clear();
        promptBackgrounds.clear();
        promptGrid.removeAllViews();
        idlePromptLabel = "";

        LinearLayout row = null;
        for (int i = 0; i < promptBank.size(); i++) {
            final FlightServerClient.Prompt prompt = promptBank.get(i);
            if (prompt.id.equals(idlePrompt))
                idlePromptLabel = prompt.label;

            if (row == null || i % PROMPTS_PER_ROW == 0) {
                row = new LinearLayout(this);
                row.setOrientation(LinearLayout.HORIZONTAL);
                promptGrid.addView(row, matchWrap());
            }

            Button button = new Button(this);
            button.setText(prompt.label);
            button.setAllCaps(false);
            button.setTextSize(13);
            button.setSingleLine(true);
            button.setOnClickListener(v -> givePrompt(prompt.id, null, prompt.label));
            button.setOnLongClickListener(v -> {
                appendLog(prompt.label + " = \"" + prompt.instruction + "\"");
                return true;
            });

            if (promptTextColors == null)
                promptTextColors = button.getTextColors();
            promptButtons.add(button);
            promptBackgrounds.add(button.getBackground());
            row.addView(button, weighted());
        }

        // Fill the last row so its buttons are as wide as the others.
        int inLastRow = promptBank.size() % PROMPTS_PER_ROW;
        if (row != null && inLastRow != 0) {
            for (int k = inLastRow; k < PROMPTS_PER_ROW; k++)
                row.addView(new View(this), weighted());
        }

        showCurrentTask();
    }

    /** Give the model a task: a bank prompt (text == null) or typed text. Only while a run is on. */
    private void givePrompt(String id, @Nullable String text, String label)
    {
        ProbeFlightRunner current = runner;
        if (current == null || !current.isRunning()) {
            appendLog("Tasks reach the model only while a run is on. Press Start first.");
            return;
        }

        activePromptNumber = current.setPrompt(id, text);
        activePromptId = id;
        activePromptLabel = label;
        showCurrentTask();
        appendLog(">> task " + activePromptNumber + ": " + label);
    }

    private void sendFreeText()
    {
        String text = editFreeText.getText().toString().trim();
        if (text.isEmpty())
            return;

        givePrompt(ProbeFlightRunner.FREE_PROMPT_ID, text, "\"" + text + "\" (typed)");

        InputMethodManager keyboard = (InputMethodManager) getSystemService(Context.INPUT_METHOD_SERVICE);
        if (keyboard != null)
            keyboard.hideSoftInputFromWindow(editFreeText.getWindowToken(), 0);
        editFreeText.clearFocus();
    }

    /** Show the task in force and mark its button. */
    private void showCurrentTask()
    {
        if (!activePromptId.isEmpty())
            textTask.setText(String.format(Locale.ENGLISH, "Task %d: %s",
                    activePromptNumber, activePromptLabel));
        else if (promptBank.isEmpty())
            textTask.setText("No task buttons from this server. A typed task still reaches the model.");
        else if (idlePromptLabel.isEmpty())
            textTask.setText("No task yet. Press a button.");
        else
            textTask.setText("No task yet: the model is told \"" + idlePromptLabel + "\". Press a button.");

        for (int i = 0; i < promptButtons.size(); i++) {
            Button button = promptButtons.get(i);
            if (promptBank.get(i).id.equals(activePromptId)) {
                button.setBackgroundColor(ACTIVE_PROMPT_COLOR);
                button.setTextColor(Color.WHITE);
            }
            else {
                button.setBackground(promptBackgrounds.get(i));
                if (promptTextColors != null)
                    button.setTextColor(promptTextColors);
            }
        }
    }

    private void confirmAndStart()
    {
        if (runner != null && runner.isRunning())
            return;

        final ProbeFlightRunner.Envelope preset = selectedPreset();
        final boolean sticks = checkSticks.isChecked();

        if (!sticks) {
            startRun(preset, false);
            return;
        }

        new AlertDialog.Builder(this)
                .setTitle("Let the model fly?")
                .setMessage("Preset " + preset + ".\n\nThe drone must already be flying inside the "
                        + "envelope. The server will command every move its config allows, and the "
                        + "model holds until you give it a task with the buttons. The run ends by "
                        + "itself at " + ProbeFlightRunner.MIN_BATTERY_PERCENT + "% battery. To take "
                        + "over, move a stick on the controller or press Stop.")
                .setPositiveButton("Start", (dialog, which) -> startRun(preset, true))
                .setNegativeButton("Cancel", null)
                .show();
    }

    private void startRun(ProbeFlightRunner.Envelope preset, boolean sticks)
    {
        emergencyLanding = false;

        File logDir = new File(getExternalFilesDir(null), "probe_flights");
        runner = new ProbeFlightRunner(makeClient(), snapshotter, preset, sticks, logDir, this);

        if (runner.start()) {
            // A new run starts without a task: the server falls back to its idle prompt.
            activePromptId = "";
            activePromptLabel = "";
            activePromptNumber = 0;
            showCurrentTask();

            setRunningUi(true);
            appendLog("--- run started (" + preset.name + (sticks ? ", MODEL FLIES" : ", observe") + ") ---");
        }
    }

    private void stopRun()
    {
        if (runner != null && runner.isRunning()) {
            runner.requestStop();
            appendLog("Stop requested - drone hovers, control returns to the RC.");
        }
    }

    private void confirmTakeoff()
    {
        new AlertDialog.Builder(this)
                .setTitle("Take off?")
                .setMessage("The drone starts its motors and climbs to about 1.2 m, then hovers. "
                        + "Fly it with the remote controller sticks as usual.")
                .setPositiveButton("Take off", (dialog, which) -> flightAction(
                        FlightControllerKey.KeyStartTakeoff, "Take-off"))
                .setNegativeButton("Cancel", null)
                .show();
    }

    /** Normal landing. If the server has the vertical axis, the run is stopped first. */
    private void land()
    {
        stopRun();
        flightAction(FlightControllerKey.KeyStartAutoLanding, "Landing");
    }

    private void flightAction(dji.sdk.keyvalue.key.DJIActionKeyInfo<EmptyMsg, EmptyMsg> key, String name)
    {
        appendLog(name + " requested.");
        KeyManager.getInstance().performAction(
                KeyTools.createKey(key),
                new CommonCallbacks.CompletionCallbackWithParam<EmptyMsg>() {
                    @Override
                    public void onSuccess(EmptyMsg emptyMsg) {
                        runOnUiThread(() -> appendLog(name + " started."));
                    }

                    @Override
                    public void onFailure(@NonNull IDJIError error) {
                        runOnUiThread(() -> appendLog(name + " failed: " + error));
                    }
                });
    }

    /**
     * Abort everything and land: stop the run without letting it touch the
     * sticks again, give control back to the remote controller, and start
     * an automatic landing (auto-confirming it if the aircraft asks).
     */
    private void emergencyStop()
    {
        appendLog(">>> EMERGENCY - landing <<<");
        emergencyLanding = true;

        if (runner != null)
            runner.notifyEmergency();

        VirtualStickManager.getInstance().setVirtualStickAdvancedModeEnabled(false);
        VirtualStickManager.getInstance().disableVirtualStick(
                new CommonCallbacks.CompletionCallback() {
                    @Override
                    public void onSuccess() {
                        Log.i(TAG, "Emergency: control returned to RC.");
                    }

                    @Override
                    public void onFailure(@NonNull IDJIError error) {
                        Log.e(TAG, "Emergency: failed returning control: " + error);
                    }
                });

        KeyManager.getInstance().listen(
                KeyTools.createKey(FlightControllerKey.KeyIsLandingConfirmationNeeded),
                this,
                (oldValue, newValue) -> {
                    if (emergencyLanding && newValue != null && newValue)
                        confirmLanding();
                });

        KeyManager.getInstance().performAction(
                KeyTools.createKey(FlightControllerKey.KeyStartAutoLanding),
                new CommonCallbacks.CompletionCallbackWithParam<EmptyMsg>() {
                    @Override
                    public void onSuccess(EmptyMsg emptyMsg) {
                        runOnUiThread(() -> appendLog("Auto landing started."));
                    }

                    @Override
                    public void onFailure(@NonNull IDJIError error) {
                        runOnUiThread(() -> appendLog("Landing command failed: " + error
                                + " (drone may already be on the ground)"));
                    }
                });
    }

    private void confirmLanding()
    {
        KeyManager.getInstance().performAction(
                KeyTools.createKey(FlightControllerKey.KeyConfirmLanding),
                new CommonCallbacks.CompletionCallbackWithParam<EmptyMsg>() {
                    @Override
                    public void onSuccess(EmptyMsg emptyMsg) {
                        Log.i(TAG, "Emergency landing confirmed.");
                    }

                    @Override
                    public void onFailure(@NonNull IDJIError error) {
                        Log.w(TAG, "Landing confirmation failed: " + error);
                    }
                });
    }

    // ==================== Runner callbacks (background thread) ====================

    @Override
    public void onInfo(String message) {
        runOnUiThread(() -> appendLog(message));
    }

    @Override
    public void onStep(String line) {
        runOnUiThread(() -> appendLog(line));
    }

    @Override
    public void onFinished(String summary, @Nullable String error) {
        runOnUiThread(() -> {
            appendLog("--- " + summary + (error != null ? " " + error : "") + " ---");
            setRunningUi(false);
        });
    }

    @Override
    public void onPrompts(List<FlightServerClient.Prompt> prompts, String idlePrompt) {
        final List<FlightServerClient.Prompt> copy = new ArrayList<>(prompts);
        runOnUiThread(() -> showPrompts(copy, idlePrompt));
    }

    @Override
    public void onBatteryLow(int percent, int limitPercent) {
        runOnUiThread(() -> {
            appendLog(">>> BATTERY " + percent + "% (limit " + limitPercent + "%) - LAND NOW <<<");
            soundAlarm();
        });
    }

    /** Three seconds of alarm tone on the alarm volume, so it is heard with the phone on silent. */
    private void soundAlarm()
    {
        try {
            final ToneGenerator tone = new ToneGenerator(AudioManager.STREAM_ALARM, 100);
            tone.startTone(ToneGenerator.TONE_CDMA_EMERGENCY_RINGBACK, 3000);
            textLog.postDelayed(tone::release, 3500);
        }
        catch (RuntimeException e) {
            // Some devices refuse a tone generator; the message in the log is still there.
            Log.w(TAG, "No alarm tone", e);
        }
    }

    // ==================== UI helpers ====================

    private void setRunningUi(boolean running)
    {
        buttonStart.setEnabled(!running);
        buttonTest.setEnabled(!running);
        buttonStop.setEnabled(running);
        editServer.setEnabled(!running);
        editToken.setEnabled(!running);
        checkSticks.setEnabled(!running);

        // During a run the setup fields make way for the task buttons.
        setupPanel.setVisibility(running ? View.GONE : View.VISIBLE);
        promptPanel.setVisibility(running ? View.VISIBLE : View.GONE);
    }

    private void appendLog(String line)
    {
        textLog.append(line + "\n");

        CharSequence text = textLog.getText();
        if (text.length() > MAX_LOG_CHARS)
            textLog.setText(text.subSequence(text.length() - MAX_LOG_CHARS / 2, text.length()));

        scrollLog.post(() -> scrollLog.fullScroll(View.FOCUS_DOWN));
    }
}
