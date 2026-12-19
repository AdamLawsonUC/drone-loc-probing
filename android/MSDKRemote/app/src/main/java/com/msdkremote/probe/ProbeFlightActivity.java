package com.msdkremote.probe;

import android.content.Context;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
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
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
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
 * Enter the server address, pick the envelope (indoor, outdoor low, outdoor
 * or an outdoor site with obstacles), test the connection, then start. With
 * "Model flies" off the loop runs as a bench test and nothing reaches the
 * aircraft.
 *
 * While a run is on, the setup fields make way for the task area. With a
 * server that has a prompt bank it holds one button per prompt, plus a box
 * for typed tasks; pressing one gives the model that task until the next
 * press. With a server that runs a fixed script (it reports pilot_prompts
 * false) there is nothing to press: the area only shows the task the
 * server's timer has given the model. The layout is built in code, so this
 * screen needs no layout or string resources.
 *
 * A status line under the EMERGENCY LAND button is always visible. It says
 * where the task buttons are (they only show during a run), whether the
 * chosen preset fits the server, and why a run did not start or stopped.
 * The first line of the log says which build this is and when it was put on
 * the phone, so an out-of-date install is easy to spot.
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
    private static final int PROBLEM_COLOR = Color.rgb(198, 40, 40);

    /** Shown in the title and the first log line. Change it whenever this screen changes. */
    private static final String APP_BUILD_LABEL = "v4.3 battery 15";

    /** In the order they are tried when the screen suggests a preset for a server. */
    private static final ProbeFlightRunner.Envelope[] PRESETS = {
            ProbeFlightRunner.INDOOR, ProbeFlightRunner.OUTDOOR_LOW,
            ProbeFlightRunner.OUTDOOR, ProbeFlightRunner.OUTDOOR_OBSTACLES,
            ProbeFlightRunner.OUTDOOR_FREE          // last: every outdoor server fits it
    };

    private final FrameSnapshotter snapshotter = new FrameSnapshotter();
    private ProbeFlightRunner runner = null;

    private volatile boolean emergencyLanding = false;

    private EditText editServer;
    private EditText editToken;
    private RadioGroup presetGroup;
    private RadioButton radioIndoor;
    private RadioButton radioLow;
    private RadioButton radioFree;
    private RadioButton radioOutdoor;
    private RadioButton radioObstacles;
    private CheckBox checkSticks;
    /** Always visible: where the task buttons are, preset problems, why a run stopped. */
    private TextView textStatus;
    @Nullable private ColorStateList statusTextColors = null;
    /** False from Start until the first frame has gone round, i.e. until the run's checks passed. */
    private boolean runConfirmed = false;
    /** Server, token, preset and "Model flies": shown between runs. */
    private LinearLayout setupPanel;
    /** Current task, task buttons and the typed-task box: shown during a run. */
    private LinearLayout promptPanel;
    private LinearLayout promptGrid;
    private TextView textTask;
    private EditText editFreeText;
    /** The typed-task box and its Send button: hidden when the server gives the tasks itself. */
    private View freeTextRow;

    /** True when the server runs a fixed script on a timer and ignores tasks from this screen. */
    private boolean timerTasks = false;
    private int timerTaskCount = 0;
    /** The task the server last reported for a frame of the current run; empty before the first. */
    private String serverTaskId = "";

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
        setTitle("Probe flight (" + APP_BUILD_LABEL + ")");

        SharedPreferences prefs = getSharedPreferences(PREFS, MODE_PRIVATE);
        editServer.setText(prefs.getString("server", DEFAULT_SERVER));
        editToken.setText(prefs.getString("token", ""));

        // The preset used last time. Indoor, the smallest envelope, on a first launch.
        String savedPreset = prefs.getString("preset", ProbeFlightRunner.INDOOR.name);
        if (ProbeFlightRunner.OUTDOOR_LOW.name.equals(savedPreset))
            presetGroup.check(radioLow.getId());
        else if (ProbeFlightRunner.OUTDOOR_FREE.name.equals(savedPreset))
            presetGroup.check(radioFree.getId());
        else if (ProbeFlightRunner.OUTDOOR.name.equals(savedPreset))
            presetGroup.check(radioOutdoor.getId());
        else if (ProbeFlightRunner.OUTDOOR_OBSTACLES.name.equals(savedPreset))
            presetGroup.check(radioObstacles.getId());

        buttonTest.setOnClickListener(v -> testConnection());
        buttonStart.setOnClickListener(v -> confirmAndStart());
        buttonStop.setOnClickListener(v -> stopRun());

        setRunningUi(false);
        setStatus("Tasks: not loaded yet. Press Test connection.", false);
        appendLog("App build: " + APP_BUILD_LABEL + " (low preset 2 to 20 m, timer tasks, task buttons, "
                + ProbeFlightRunner.MIN_BATTERY_PERCENT + "% battery rule, 10 failed requests end a run). "
                + installedText());
        appendLog("1. Start the flight server (wolfgang or the cloud machine) and the tunnel on the laptop.\n"
                + "2. Pick the preset that matches the server config, then Test connection.\n"
                + "3. Take off, fly into the envelope, tick 'Model flies', Start.\n"
                + "4. Fixed-script server: nothing to press, the timer gives the tasks. "
                + "Button server: give the tasks with the buttons that appear.\n"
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

        // One preset per line: the labels are too long to sit side by side in portrait.
        RadioGroup group = new RadioGroup(this);
        presetGroup = group;
        group.setOrientation(RadioGroup.VERTICAL);
        radioIndoor = new RadioButton(this);
        radioIndoor.setId(View.generateViewId());
        radioIndoor.setText("Indoor (" + describe(ProbeFlightRunner.INDOOR) + ")");
        radioLow = new RadioButton(this);
        radioLow.setId(View.generateViewId());
        radioLow.setText(String.format(Locale.ENGLISH, "Outdoor, low (%s, area %.0f m across)",
                describe(ProbeFlightRunner.OUTDOOR_LOW), 2 * ProbeFlightRunner.OUTDOOR_LOW.maxRadiusM));
        radioOutdoor = new RadioButton(this);
        radioOutdoor.setId(View.generateViewId());
        radioOutdoor.setText("Outdoor, open ground (" + describe(ProbeFlightRunner.OUTDOOR) + ")");
        radioObstacles = new RadioButton(this);
        radioObstacles.setId(View.generateViewId());
        radioObstacles.setText("Outdoor, obstacles (" + describe(ProbeFlightRunner.OUTDOOR_OBSTACLES)
                + ", server --floor-m)");
        radioFree = new RadioButton(this);
        radioFree.setId(View.generateViewId());
        radioFree.setText("Outdoor, no limits (the pilot is the limit)");
        group.addView(radioIndoor);
        group.addView(radioFree);
        group.addView(radioLow);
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

        textStatus = new TextView(this);
        textStatus.setTypeface(Typeface.DEFAULT_BOLD);
        textStatus.setTextSize(14);
        statusTextColors = textStatus.getTextColors();
        root.addView(textStatus, matchWrap());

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
        freeTextRow = textRow;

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
        if (radioLow.isChecked())
            return ProbeFlightRunner.OUTDOOR_LOW;
        if (radioFree.isChecked())
            return ProbeFlightRunner.OUTDOOR_FREE;
        if (radioObstacles.isChecked())
            return ProbeFlightRunner.OUTDOOR_OBSTACLES;
        return ProbeFlightRunner.OUTDOOR;
    }

    private static String presetLabel(ProbeFlightRunner.Envelope preset)
    {
        if (preset == ProbeFlightRunner.INDOOR)
            return "Indoor";
        if (preset == ProbeFlightRunner.OUTDOOR_LOW)
            return "Outdoor, low";
        if (preset == ProbeFlightRunner.OUTDOOR_FREE)
            return "Outdoor, no limits";
        if (preset == ProbeFlightRunner.OUTDOOR_OBSTACLES)
            return "Outdoor, obstacles";
        return "Outdoor, open ground";
    }

    /** The first preset this server's envelope fits inside, or null if none does. */
    @Nullable
    private static ProbeFlightRunner.Envelope fittingPreset(FlightServerClient.Health health)
    {
        for (ProbeFlightRunner.Envelope preset : PRESETS) {
            if (ProbeFlightRunner.envelopeProblem(preset, health) == null)
                return preset;
        }
        return null;
    }

    /** The always-visible line under the EMERGENCY LAND button. Problems are shown in red. */
    private void setStatus(String text, boolean problem)
    {
        textStatus.setText(text);
        if (problem)
            textStatus.setTextColor(PROBLEM_COLOR);
        else if (statusTextColors != null)
            textStatus.setTextColor(statusTextColors);
    }

    /** After a successful Test connection: are the task buttons loaded, and does the preset fit? */
    private void showConnectionStatus(FlightServerClient.Health health)
    {
        ProbeFlightRunner.Envelope chosen = selectedPreset();
        String problem = ProbeFlightRunner.envelopeProblem(chosen, health);

        if (problem != null) {
            ProbeFlightRunner.Envelope fits = fittingPreset(health);
            String text;
            if (Double.isNaN(health.floorM) || Double.isNaN(health.ceilingM))
                text = problem;
            else
                text = String.format(Locale.ENGLISH,
                        "WRONG PRESET: this server flies %.0f to %.0f m, which does not fit \"%s\". %s",
                        health.floorM, health.ceilingM, presetLabel(chosen),
                        (fits != null)
                                ? "Choose \"" + presetLabel(fits) + "\" before Start."
                                : "No preset in this app fits it: check the server config.");
            setStatus(text, true);
            appendLog(text);
            return;
        }

        if (!health.pilotPrompts)
            setStatus(String.format(Locale.ENGLISH,
                    "Connected. The server gives the tasks itself, on a timer (%d in its script). "
                            + "Nothing to press: take off, then Start.", health.taskCount), false);
        else if (health.prompts.isEmpty())
            setStatus("Connected. This server config has no task buttons.", false);
        else
            setStatus(String.format(Locale.ENGLISH,
                    "Connected: %d task buttons loaded. They appear here once a run is on "
                            + "(take off, then Start).", health.prompts.size()), false);
    }

    /** When this copy of the app was last put on the phone, so an out-of-date install is easy to spot. */
    private String installedText()
    {
        try {
            long updated = getPackageManager().getPackageInfo(getPackageName(), 0).lastUpdateTime;
            return "Installed on this phone "
                    + new SimpleDateFormat("d MMM HH:mm", Locale.ENGLISH).format(new Date(updated)) + ".";
        }
        catch (PackageManager.NameNotFoundException | RuntimeException e) {
            return "Install time not available.";
        }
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
                if (health != null) {
                    showPrompts(health);
                    showConnectionStatus(health);
                }
                else {
                    setStatus("No connection to the flight server. Details are in the log.", true);
                }
                reportAircraftHeightLimit();
                reportAircraftBatteryWarning(health);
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
        if (!health.pilotPrompts)
            return "Tasks: the server gives them itself, on a timer (" + health.taskCount
                    + " in its script). No buttons, and nothing typed here reaches the model.";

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

    // ==================== The drone's own low-battery warning ====================

    /** DJI's name for the aircraft's low-battery warning level, and the range it accepts, in percent. */
    private static final String BATTERY_WARNING_KEY = "LowBatteryWarningThreshold";
    private static final int BATTERY_WARNING_MIN = 15;
    private static final int BATTERY_WARNING_MAX = 50;

    /**
     * The aircraft has a low-battery warning level of its own, apart from this
     * app's battery rule. From that level down the remote controller beeps
     * without stopping. On the pilot's Mini 3 the beeping began where the runs
     * ended, at 30 %, so with runs ending at 15 % it would sound through the
     * last part of every run.
     *
     * This prints the aircraft's level. If the server config asks for a level
     * (envelope.aircraft_battery_warning_pct) and the aircraft's differs, it
     * sets the aircraft's to it and reads it back. DJI accepts 15 to 50 %, so
     * the beeping cannot be moved below 15 % or turned off. The setting stays
     * on the aircraft afterwards, also when it is flown with DJI Fly. Without
     * the config line nothing on the aircraft is changed.
     *
     * The key is looked up by name at run time. If this SDK version does not
     * have it, the line says so and nothing else is affected.
     */
    private void reportAircraftBatteryWarning(@Nullable FlightServerClient.Health health)
    {
        double asked = (health != null) ? health.aircraftBatteryWarningPct : 0.0;
        final int wanted = (asked > 0)
                ? Math.max(BATTERY_WARNING_MIN, Math.min(BATTERY_WARNING_MAX, (int) Math.round(asked)))
                : 0;
        try {
            for (DJIKeyInfo<?> info : FlightControllerKey.getKeyList()) {
                if (BATTERY_WARNING_KEY.equals(info.getIdentifier()) && info.isCanGet()) {
                    readBatteryWarning(info, wanted, -1);
                    return;
                }
            }
            appendLog(batteryWarningUnknown("not readable from this app"));
        }
        catch (Exception e) {
            Log.w(TAG, "Low-battery warning lookup failed", e);
            appendLog(batteryWarningUnknown("not readable from this app"));
        }
    }

    private static String batteryWarningUnknown(String why)
    {
        return "Drone's own low-battery warning: " + why + ". The controller may beep before a run ends.";
    }

    /** previous is -1 for the first read, and the level before the change for the read that follows one. */
    private <T> void readBatteryWarning(DJIKeyInfo<T> info, int wanted, int previous)
    {
        KeyManager.getInstance().getValue(
                DJIKey.create(info),
                new CommonCallbacks.CompletionCallbackWithParam<T>() {
                    @Override
                    public void onSuccess(T value) {
                        runOnUiThread(() -> onBatteryWarningRead(info, value, wanted, previous));
                    }

                    @Override
                    public void onFailure(@NonNull IDJIError error) {
                        runOnUiThread(() -> appendLog(batteryWarningUnknown("no answer (" + error + ")")));
                    }
                });
    }

    private void onBatteryWarningRead(DJIKeyInfo<?> info, @Nullable Object value, int wanted, int previous)
    {
        if (!(value instanceof Integer)) {
            appendLog(batteryWarningUnknown("the drone answered " + value));
            return;
        }
        final int level = (Integer) value;
        final String beeps = String.format(Locale.ENGLISH, " The controller beeps from %d%% down.", level);

        if (previous >= 0) {
            // The read that follows a change: say what the aircraft holds now, whatever was asked for.
            appendLog(String.format(Locale.ENGLISH,
                    "Drone's own low-battery warning: was %d%%, now %d%%%s. It stays on the drone, also under DJI Fly.",
                    previous, level, (level == wanted) ? "" : " (asked for " + wanted + "%)") + beeps);
            return;
        }
        if (wanted <= 0 || level == wanted) {
            appendLog(String.format(Locale.ENGLISH, "Drone's own low-battery warning: %d%%.", level) + beeps);
            return;
        }
        if (!info.isCanSet()) {
            appendLog(String.format(Locale.ENGLISH,
                    "Drone's own low-battery warning: %d%%. This app cannot change it to %d%%.", level, wanted)
                    + beeps);
            return;
        }

        @SuppressWarnings("unchecked")   // the value just read is an Integer, so this key holds Integers
        DJIKeyInfo<Integer> typed = (DJIKeyInfo<Integer>) info;
        setBatteryWarning(typed, wanted, level);
    }

    private void setBatteryWarning(DJIKeyInfo<Integer> info, int wanted, int before)
    {
        KeyManager.getInstance().setValue(
                DJIKey.create(info),
                Integer.valueOf(wanted),
                new CommonCallbacks.CompletionCallback() {
                    @Override
                    public void onSuccess() {
                        runOnUiThread(() -> readBatteryWarning(info, wanted, before));
                    }

                    @Override
                    public void onFailure(@NonNull IDJIError error) {
                        runOnUiThread(() -> appendLog(String.format(Locale.ENGLISH,
                                "Drone's own low-battery warning: %d%%. The drone refused %d%% (%s). "
                                        + "The controller beeps from %d%% down.", before, wanted, error, before)));
                    }
                });
    }

    // ==================== Tasks for the model ====================

    /**
     * Build the task area for a server: one button per prompt of its bank, three to a row, in
     * the server's order. A server that gives the tasks itself gets no buttons and no typed-task box.
     */
    private void showPrompts(FlightServerClient.Health health)
    {
        final String idlePrompt = health.idlePrompt;
        timerTasks = !health.pilotPrompts;
        timerTaskCount = health.taskCount;
        freeTextRow.setVisibility(timerTasks ? View.GONE : View.VISIBLE);

        promptBank.clear();
        if (!timerTasks)
            promptBank.addAll(health.prompts);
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
        if (timerTasks) {
            appendLog("This server gives the tasks itself, on a timer. Nothing was sent.");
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
        if (timerTasks)
            textTask.setText(serverTaskId.isEmpty()
                    ? String.format(Locale.ENGLISH, "The server's timer gives the tasks (%d in its script). "
                            + "Nothing to press.", timerTaskCount)
                    : "Timer task now: " + serverTaskId + ". Move a stick or press Stop to take over.");
        else if (!activePromptId.isEmpty())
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

        getSharedPreferences(PREFS, MODE_PRIVATE).edit().putString("preset", preset.name).apply();

        if (!sticks) {
            startRun(preset, false);
            return;
        }

        new AlertDialog.Builder(this)
                .setTitle("Let the model fly?")
                .setMessage("Preset " + preset + ".\n\nThe drone must already be flying inside the "
                        + "envelope. The server will command every move its config allows. "
                        + (timerTasks
                                ? "Its timer gives the model the tasks: there is nothing to press. "
                                : "The model holds until you give it a task with the buttons. ")
                        + "The run ends by itself at " + ProbeFlightRunner.MIN_BATTERY_PERCENT
                        + "% battery. To take over, move a stick on the controller or press Stop.")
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
            serverTaskId = "";
            showCurrentTask();

            runConfirmed = false;
            setStatus("Starting: checking the server and the drone ...", false);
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
        runOnUiThread(() -> {
            appendLog(line);
            if (!runConfirmed) {
                // The first frame has gone round: the server, the preset and the drone all checked out.
                runConfirmed = true;
                if (timerTasks)
                    setStatus(checkSticks.isChecked()
                            ? "RUN ON: the model is flying the server's timed script by itself. "
                                    + "Move a stick or press Stop to take over."
                            : "RUN ON (observe: nothing reaches the drone). The server's timer gives the tasks.",
                            false);
                else
                    setStatus(checkSticks.isChecked()
                            ? "RUN ON: the model is flying. Give it its tasks with the buttons below."
                            : "RUN ON (observe: nothing reaches the drone). The task buttons are below.", false);
            }
        });
    }

    @Override
    public void onFinished(String summary, @Nullable String error) {
        runOnUiThread(() -> {
            appendLog("--- " + summary + (error != null ? " " + error : "") + " ---");
            setRunningUi(false);

            // Keep the reason on screen: the log scrolls, and a run that never started looks like nothing happened.
            if (error != null)
                setStatus((runConfirmed ? "RUN STOPPED: " : "RUN DID NOT START: ") + error, true);
            else
                setStatus("Run ended: " + summary, summary.startsWith("BATTERY"));
        });
    }

    @Override
    public void onTasks(FlightServerClient.Health health) {
        runOnUiThread(() -> showPrompts(health));
    }

    @Override
    public void onServerTask(String taskId) {
        runOnUiThread(() -> {
            serverTaskId = taskId;
            if (timerTasks) {
                showCurrentTask();
                appendLog(">> timer task: " + taskId);
            }
        });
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
