// =============================================
// APP.JS — Attention Drift Detector
// Core AI detection logic using MediaPipe FaceMesh
// =============================================

// ====================================================
// SECTION 1: GLOBAL STATE VARIABLES
// ====================================================

let faceMesh = null;
// faceMesh → Will hold the MediaPipe FaceMesh AI model instance.
// null means not yet initialized.
// 'let' → Variable that can be reassigned later.

let camera = null;
// MediaPipe Camera utility object.
// Manages video stream → sends frames to FaceMesh.

let isRunning = false;
// Boolean flag: is a session currently active?
// Used to prevent detection running after End is clicked.

let sessionStartTime = null;
// Stores the Date.now() timestamp when session started.
// Used to calculate elapsed time.

let timerInterval = null;
// Stores the setInterval ID for the session timer.
// We need this ID to stop the timer later with clearInterval.

// ---- Detection Counters ----
let blinkCount = 0;       // Total blinks this session
let gazeAlertCount = 0;   // Total gaze-away alerts
let headAlertCount = 0;   // Total head-turn alerts

// ---- Blink Detection State ----
let eyeClosedFrames = 0;
// Counts consecutive frames where eyes are closed.
// A single blink happens very fast — eyes close and open in ~150-300ms.
// At 30fps, that's ~4-9 frames. We check for minimum frames to avoid false positives.

let blinkDetected = false;
// Prevents counting the SAME blink multiple times.
// Once a blink is counted, this is true until eyes open again.

const EAR_THRESHOLD = 0.25;
// Eye Aspect Ratio threshold.
// EAR is a number measuring how open your eye is.
// Open eye → EAR ≈ 0.3–0.4
// Closed eye → EAR ≈ 0.0–0.15
// We use 0.25 as the cutoff: below this = eyes closed.
// 'const' → Cannot be reassigned. It's a constant.

const BLINK_FRAMES = 2;
// Minimum frames eyes must be closed to count as blink.
// At 30fps, 2 frames = ~67ms. Prevents noise from flickering.

// ---- Gaze Detection State ----
let gazeOffCount = 0;
// Consecutive frames where gaze is off-screen.
// We need sustained looking away, not a momentary glance.

const GAZE_FRAMES = 15;
// 15 frames ≈ 0.5 seconds of looking away before alert.
// Prevents alerting on normal brief eye movements.

let lastGazeAlert = 0;
// Timestamp of last gaze alert.
// Used to avoid spamming alerts every frame.

// ---- Head Pose Detection State ----
let headOffCount = 0;     // Consecutive frames head is turned
const HEAD_FRAMES = 15;   // Frames before head alert triggers
let lastHeadAlert = 0;    // Timestamp of last head alert

// ---- Alert Storage ----
let alertLog = [];
// Array storing all alerts for the CURRENT session.
// Each entry: { type, message, time, cssClass }

let sessionHistory = JSON.parse(localStorage.getItem('sessionHistory')) || [];
// localStorage → Browser's built-in key-value storage. Persists across page refreshes.
// localStorage.getItem('sessionHistory') → Gets saved string, or null if nothing saved.
// JSON.parse() → Converts JSON string back to JavaScript array/object.
// || [] → If null (first time), use empty array as default.

// ====================================================
// SECTION 2: DOM ELEMENT REFERENCES
// ====================================================

const video = document.getElementById('video');
// document.getElementById() → Finds the HTML element with that ID.
// Returns a reference to the <video> element.

const canvas = document.getElementById('canvas');
// Reference to our drawing canvas.

const ctx = canvas.getContext('2d');
// getContext('2d') → Gets the 2D drawing context.
// 'ctx' is the object we use to draw on the canvas.
// Example: ctx.fillRect(), ctx.arc(), ctx.drawImage()

// ====================================================
// SECTION 3: MATH HELPERS
// ====================================================

function dist(p1, p2) {
  // Calculates Euclidean distance between two 2D points.
  // Euclidean distance = straight-line distance (Pythagoras theorem).
  // Formula: √((x2-x1)² + (y2-y1)²)
  // p1, p2 → Objects with .x and .y properties.
  return Math.sqrt(
    Math.pow(p1.x - p2.x, 2) +  // (x difference)²
    Math.pow(p1.y - p2.y, 2)     // + (y difference)²
  );
  // Math.pow(a, 2) = a²
  // Math.sqrt() = square root
}

// ====================================================
// SECTION 4: EAR (EYE ASPECT RATIO) CALCULATION
// ====================================================

function calculateEAR(eyeLandmarks) {
  // Eye Aspect Ratio — published by Soukupová & Čech (2016).
  // Measures how open/closed an eye is using 6 landmark points.
  //
  // The 6 points form an ellipse around the eye:
  //   p0 -------- p3        (horizontal, outer to inner corner)
  //      p1    p2           (top edge)
  //      p5    p4           (bottom edge)
  //
  // EAR = (|p1-p5| + |p2-p4|) / (2 × |p0-p3|)
  //       = (two vertical heights) / (twice horizontal width)
  //
  // Open eye → tall ellipse → high EAR (~0.3)
  // Closed eye → flat line → low EAR (~0.0)

  const v1 = dist(eyeLandmarks[1], eyeLandmarks[5]); // Vertical pair 1
  const v2 = dist(eyeLandmarks[2], eyeLandmarks[4]); // Vertical pair 2
  const h  = dist(eyeLandmarks[0], eyeLandmarks[3]); // Horizontal (eye width)

  return (v1 + v2) / (2.0 * h);
  // Two verticals summed, divided by twice the horizontal.
  // The 2.0 normalizes for the fact we have 2 vertical pairs but 1 horizontal.
}

// ====================================================
// SECTION 5: INITIALIZE MEDIAPIPE FACEMESH
// ====================================================

function initFaceMesh() {
  faceMesh = new FaceMesh({
    // FaceMesh class comes from the face_mesh.js CDN script we loaded in HTML.
    locateFile: (file) => {
      // MediaPipe needs to load additional model files (.tflite, .wasm, etc.).
      // locateFile tells it WHERE to find these files.
      // 'file' → filename that MediaPipe asks for.
      // We point it to the jsdelivr CDN.
      return `https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh/${file}`;
    }
  });

  faceMesh.setOptions({
    maxNumFaces: 1,
    // Detect only 1 face. More faces = slower performance.
    // For attention monitoring, we only care about the user's face.

    refineLandmarks: true,
    // CRITICAL OPTION. When true, FaceMesh gives 478 landmarks instead of 468.
    // The extra 10 landmarks are the IRIS (5 per eye).
    // Iris landmarks let us track exact gaze direction!
    // Without this, gaze detection is much less accurate.

    minDetectionConfidence: 0.5,
    // Minimum confidence (0-1) to initially detect a face.
    // 0.5 = 50%. Lower = more sensitive but more false positives.

    minTrackingConfidence: 0.5
    // Minimum confidence to continue TRACKING an already-detected face.
    // Once face is found, this is the threshold to keep tracking it.
  });

  faceMesh.onResults(onResults);
  // onResults() → Our callback function.
  // MediaPipe calls this automatically for EVERY video frame.
  // This is where all our detection logic runs.
}

// ====================================================
// SECTION 6: MAIN DETECTION CALLBACK
// ====================================================

function onResults(results) {
  // Called every frame (~30 times per second) by MediaPipe.
  // 'results' object contains face detection data.

  if (!isRunning) return;
  // Guard clause: if session ended, do nothing.
  // '!' = NOT operator. !false = true, !true = false.

  // Sync canvas size with actual video dimensions.
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  // video.videoWidth/Height → Actual pixel dimensions of webcam feed.
  // We resize canvas to match so our landmark dots are correctly positioned.

  ctx.clearRect(0, 0, canvas.width, canvas.height);
  // clearRect → Erases entire canvas.
  // Parameters: x, y, width, height of rectangle to clear.
  // Must clear previous frame's drawings before drawing new ones.

  if (!results.multiFaceLandmarks || results.multiFaceLandmarks.length === 0) {
    // results.multiFaceLandmarks → Array of faces detected.
    // Each face has 478 landmarks (with refineLandmarks:true).
    // If array is empty or undefined → no face detected.
    showToast('⚠️ No face detected!');
    return; // Stop processing this frame.
  }

  const landmarks = results.multiFaceLandmarks[0];
  // [0] → First (only) face. Array index starts at 0.
  // landmarks → Array of 478 objects, each: { x: 0.5, y: 0.3, z: -0.02 }
  // x, y are NORMALIZED (0.0 to 1.0) — not actual pixels.
  // To get pixel position: x * canvas.width, y * canvas.height.
  // z → depth (negative = closer to camera). We mostly ignore z.

  detectBlink(landmarks);     // Run blink detection
  detectGaze(landmarks);      // Run gaze detection
  detectHeadPose(landmarks);  // Run head pose detection
  // Draw dots on canvas
}

// ====================================================
// SECTION 7: BLINK DETECTION
// ====================================================

function detectBlink(landmarks) {
  // MediaPipe Face Mesh landmark indices for eyes:
  // These are specific indices in the 478-point array.
  // Determined by MediaPipe's face topology map.
  //
  // Left eye indices:  33, 160, 158, 133, 153, 144
  // Right eye indices: 362, 385, 387, 263, 373, 380
  //
  // Each set follows the EAR pattern: [outer, top1, top2, inner, bottom2, bottom1]

  const leftEye = [
    landmarks[33],   // Outer corner of left eye
    landmarks[160],  // Upper eyelid, closer to outer corner
    landmarks[158],  // Upper eyelid, closer to inner corner
    landmarks[133],  // Inner corner of left eye
    landmarks[153],  // Lower eyelid, closer to inner corner
    landmarks[144]   // Lower eyelid, closer to outer corner
  ];

  const rightEye = [
    landmarks[362],  // Outer corner of right eye
    landmarks[385],  // Upper eyelid
    landmarks[387],  // Upper eyelid
    landmarks[263],  // Inner corner of right eye
    landmarks[373],  // Lower eyelid
    landmarks[380]   // Lower eyelid
  ];

  const leftEAR  = calculateEAR(leftEye);   // EAR for left eye
  const rightEAR = calculateEAR(rightEye);  // EAR for right eye
  const avgEAR   = (leftEAR + rightEAR) / 2;
  // Average both eyes. More robust than single eye.
  // People might squint one eye (wink). Both helps reduce false triggers.

  if (avgEAR < EAR_THRESHOLD) {
    // Eyes are closed (EAR below our threshold of 0.25)
    eyeClosedFrames++;
    // Increment consecutive closed frame count.

    if (eyeClosedFrames >= BLINK_FRAMES && !blinkDetected) {
      // Eyes closed for at least BLINK_FRAMES frames AND
      // we haven't already counted this blink (blinkDetected is false).
      blinkCount++;
      blinkDetected = true;
      // Set flag so we don't count this blink again next frame.

      document.getElementById('blinkCount').textContent = blinkCount;
      // Update the stat card on screen.
      // .textContent → Sets the text inside an element.

      if (eyeClosedFrames > 10) {
        // Eyes closed for >10 frames ≈ 333ms = possibly drowsy (not just blinking).
        // Normal blink = 150-400ms. Drowsy closing = longer.
        addAlert('blink', '😴 Extended eye closure — possible drowsiness!', 'blink');
      }
    }
  } else {
    // Eyes are open
    if (eyeClosedFrames >= BLINK_FRAMES) {
      blinkDetected = false;
      // Reset flag. Ready to detect next blink.
    }
    eyeClosedFrames = 0;
    // Reset closed frame counter.
  }
}

// ====================================================
// SECTION 8: GAZE DETECTION
// ====================================================

function detectGaze(landmarks) {
  // With refineLandmarks:true, MediaPipe gives us IRIS landmarks.
  // Iris landmark indices:
  //   Left iris center:  468
  //   Right iris center: 473
  //
  // We calculate where the iris is RELATIVE to the eye corners.
  // This gives us gaze direction.
  //
  // Iris ratio = (iris_x - outer_corner_x) / (inner_corner_x - outer_corner_x)
  // 0.0 = iris all the way to outer corner (looking to one side)
  // 0.5 = iris centered (looking straight ahead)
  // 1.0 = iris all the way to inner corner (looking other side)
  //
  // Note: webcam is MIRRORED. Left on screen = your right eye in reality.

  const leftIris  = landmarks[468];  // Left iris center
  const leftOuter = landmarks[33];   // Left eye outer corner
  const leftInner = landmarks[133];  // Left eye inner corner

  const rightIris  = landmarks[473]; // Right iris center
  const rightOuter = landmarks[362]; // Right eye outer corner
  const rightInner = landmarks[263]; // Right eye inner corner

  // Horizontal gaze ratio for left eye
  const leftRatio  = (leftIris.x  - leftOuter.x)  / (leftInner.x  - leftOuter.x);
  // Horizontal gaze ratio for right eye
  const rightRatio = (rightIris.x - rightOuter.x) / (rightInner.x - rightOuter.x);

  const avgRatio = (leftRatio + rightRatio) / 2;
  // Average of both eyes for robustness.

  // Vertical gaze for left eye
  const leftEyeTop    = landmarks[159]; // Top of left eye
  const leftEyeBottom = landmarks[145]; // Bottom of left eye
  const leftVertRatio = (landmarks[468].y - leftEyeTop.y) / (leftEyeBottom.y - leftEyeTop.y);
  // Same idea vertically: 0 = looking up, 0.5 = center, 1 = looking down.

  // Determine if person is looking away
  const isLookingAway =
    avgRatio < 0.35 ||     // Looking too far left
    avgRatio > 0.65 ||     // Looking too far right
    leftVertRatio < 0.3 || // Looking too far up
    leftVertRatio > 0.7;   // Looking too far down
  // These thresholds were tuned by trial. ±15% from center (0.5) in each direction.

  if (isLookingAway) {
    gazeOffCount++;
    if (gazeOffCount >= GAZE_FRAMES) {
      // Has been looking away for at least 15 frames (~0.5 seconds)
      const now = Date.now();
      // Date.now() → Current time in milliseconds since Jan 1, 1970 (Unix timestamp).

      if (now - lastGazeAlert > 3000) {
        // Only alert if at least 3000ms (3 seconds) since last gaze alert.
        // Prevents alert spam when continuously looking away.
        gazeAlertCount++;
        document.getElementById('gazeAlerts').textContent = gazeAlertCount;
        lastGazeAlert = now;
        addAlert('gaze', '👀 Gaze drift detected! Focus on screen.', 'gaze');
        showToast('👀 Look at the screen!');
      }
    }
  } else {
    gazeOffCount = 0; // Reset: they're looking at screen again.
  }
}

// ====================================================
// SECTION 9: HEAD POSE DETECTION
// ====================================================

function detectHeadPose(landmarks) {
  // We estimate head rotation by comparing the nose tip position
  // to the geometric center of the face.
  //
  // When head faces forward → nose is roughly centered between cheeks and
  // vertically between forehead and chin.
  //
  // When head turns left/right → nose moves toward that side.
  // When head tilts up/down → nose moves up or down.
  //
  // Key landmarks:
  //   Nose tip:      1
  //   Forehead top:  10
  //   Chin:          152
  //   Left cheek:    234
  //   Right cheek:   454

  const noseTip    = landmarks[1];
  const faceTop    = landmarks[10];  // Forehead
  const faceBottom = landmarks[152]; // Chin
  const leftCheek  = landmarks[234];
  const rightCheek = landmarks[454];

  // Face center coordinates
  const faceCenterX = (leftCheek.x + rightCheek.x) / 2;
  const faceCenterY = (faceTop.y + faceBottom.y) / 2;

  // Face dimensions (for normalization)
  const faceWidth  = Math.abs(rightCheek.x - leftCheek.x);
  const faceHeight = Math.abs(faceBottom.y - faceTop.y);
  // Math.abs() → Absolute value (removes negative sign).

  // Normalized deviation of nose from face center.
  const horizontalDeviation = Math.abs(noseTip.x - faceCenterX) / faceWidth;
  // Dividing by faceWidth normalizes it to face size.
  // Someone far from camera has a smaller face but same ratio.
  // 0 = nose exactly centered. 0.15 = nose 15% of face width off-center.

  const verticalDeviation = Math.abs(noseTip.y - faceCenterY) / faceHeight;

  const isHeadTurned = horizontalDeviation > 0.15 || verticalDeviation > 0.2;
  // >15% horizontal offset = head turned left/right.
  // >20% vertical offset = head tilted up/down.

  if (isHeadTurned) {
    headOffCount++;
    if (headOffCount >= HEAD_FRAMES) {
      const now = Date.now();
      if (now - lastHeadAlert > 3000) {
        headAlertCount++;
        document.getElementById('headAlerts').textContent = headAlertCount;
        lastHeadAlert = now;

        // Determine direction of head turn
        let direction = 'away';
        if (noseTip.x < faceCenterX - 0.05 * faceWidth)      direction = 'left';
        else if (noseTip.x > faceCenterX + 0.05 * faceWidth)  direction = 'right';
        else if (noseTip.y < faceCenterY - 0.05 * faceHeight) direction = 'up';
        else if (noseTip.y > faceCenterY + 0.05 * faceHeight) direction = 'down';
        // Note: in normalized coords, y increases downward (0=top, 1=bottom).

        addAlert('head', `🔄 Head turned ${direction}! Stay focused.`, 'head');
        showToast(`🔄 Head turned ${direction}!`);
      }
    }
  } else {
    headOffCount = 0;
  }
}

// ====================================================
// SECTION 10: DRAW FACE LANDMARKS ON CANVAS
// ====================================================

function drawLandmarks(landmarks) {
  // Draws colored dots on the canvas to visualize what MediaPipe sees.
  // This is purely visual — helps user know the AI is tracking them.

  ctx.save();
  // ctx.save() → Saves current canvas drawing state.
  // Allows us to make temporary style changes and restore later with ctx.restore().

  // ---- Draw Eye Landmarks (purple dots) ----
  const eyePoints = [33, 133, 362, 263, 160, 158, 144, 153, 385, 387, 380, 373];
  // Array of landmark indices for both eyes.

  eyePoints.forEach(idx => {
    // forEach → Loops over each index in the array.
    // idx → Current index value.

    const lm = landmarks[idx];
    // Get the landmark object { x, y, z }

    ctx.beginPath();
    // Start a new drawing path. Required before drawing shapes.

    ctx.arc(
      lm.x * canvas.width,   // X pixel position (normalized → pixels)
      lm.y * canvas.height,  // Y pixel position
      2,                      // Radius of circle in pixels
      0,                      // Start angle (0 radians)
      2 * Math.PI             // End angle (full circle = 2π radians)
    );
    // ctx.arc() draws a circle. Math.PI ≈ 3.14159.

    ctx.fillStyle = '#6c63ff'; // Purple color
    ctx.fill();                // Fill the circle with fillStyle color
  });

  // ---- Draw Iris Points (teal, larger) ----
  if (landmarks[468] && landmarks[473]) {
    // Check iris landmarks exist (only with refineLandmarks:true).
    [468, 473].forEach(idx => {
      const lm = landmarks[idx];
      ctx.beginPath();
      ctx.arc(lm.x * canvas.width, lm.y * canvas.height, 4, 0, 2 * Math.PI);
      // 4px radius — bigger than eye points so iris is visible.
      ctx.fillStyle = '#00d4aa'; // Teal
      ctx.fill();
    });
  }

  // ---- Draw Nose Tip (orange, biggest) ----
  const nose = landmarks[1]; // Nose tip index
  ctx.beginPath();
  ctx.arc(nose.x * canvas.width, nose.y * canvas.height, 5, 0, 2 * Math.PI);
  ctx.fillStyle = '#ffa502'; // Orange
  ctx.fill();

  ctx.restore();
  // Restore canvas state to before our ctx.save().
  // Clears any fillStyle or other settings we changed.
}

// ====================================================
// SECTION 11: ALERT MANAGEMENT
// ====================================================

function addAlert(type, message, cssClass) {
  // type → string like 'gaze', 'head', 'blink'
  // message → The alert text
  // cssClass → CSS class for styling the alert item

  const time = new Date().toLocaleTimeString();
  // new Date() → Current date and time object.
  // .toLocaleTimeString() → Formats as "14:35:22" (local timezone).

  const alertObj = { type, message, time, cssClass };
  // Create object with shorthand property syntax (ES6).
  // Same as: { type: type, message: message, time: time, cssClass: cssClass }

  alertLog.push(alertObj);
  // .push() → Adds item to END of array. Modifies array in place.

  // ---- Update the Live Alert Feed on screen ----
  const feedDiv = document.getElementById('alertFeed');
  const item = document.createElement('div');
  // document.createElement('div') → Creates a new <div> element in memory.
  // Not yet on screen — we add it next.

  item.className = `alert-item ${cssClass}`;
  // Sets the element's class. Template literal (backticks) allows variable insertion.
  // Result example: "alert-item gaze"

  item.innerHTML = `
    <span>${message}</span>
    <span class="alert-time">${time}</span>
  `;
  // innerHTML → Sets HTML content of the element.
  // <span> → Inline element (like a word within text).
  // This creates two spans: one for message, one for time.

  feedDiv.prepend(item);
  // prepend() → Adds item as the FIRST child (top of feed).
  // So newest alerts appear at the top.

  // ---- Limit feed to 20 items (performance) ----
  while (feedDiv.children.length > 20) {
    feedDiv.removeChild(feedDiv.lastChild);
    // .children → HTMLCollection of child elements.
    // .lastChild → Last child element.
    // removeChild() → Removes that element from DOM.
    // DOM = Document Object Model (the live HTML structure in memory).
  }
}

// ====================================================
// SECTION 12: TOAST NOTIFICATION
// ====================================================

let toastTimeout = null;
// Stores timeout ID so we can cancel it if a new toast comes before the old one hides.

function showToast(message) {
  const toast = document.getElementById('toast');
  toast.textContent = message;      // Set message text
  toast.classList.add('show');      // Add 'show' class → CSS makes it visible
  // classList → The list of CSS classes on an element.
  // .add('show') → Adds 'show' to the list.

  clearTimeout(toastTimeout);
  // Cancel any previous scheduled hide (prevents conflicts).

  toastTimeout = setTimeout(() => {
    toast.classList.remove('show');
    // Remove 'show' class → CSS hides it (opacity:0, slides down).
  }, 2500);
  // setTimeout → Runs the function after 2500 milliseconds (2.5 seconds).
  // () => { ... } → Arrow function (ES6 shorthand for anonymous function).
}

// ====================================================
// SECTION 13: SESSION TIMER
// ====================================================

function updateTimer() {
  if (!sessionStartTime) return;
  // Guard: don't run if session hasn't started.

  const elapsed = Math.floor((Date.now() - sessionStartTime) / 1000);
  // Date.now() - sessionStartTime → Milliseconds since session started.
  // / 1000 → Convert to seconds.
  // Math.floor() → Round DOWN to nearest integer (no decimals).

  const mins = String(Math.floor(elapsed / 60)).padStart(2, '0');
  // Math.floor(elapsed / 60) → Full minutes elapsed.
  // String() → Convert number to string so we can use padStart.
  // .padStart(2, '0') → If string is 1 char, add '0' in front.
  //   Example: "3" → "03". "12" stays "12". Creates MM format.

  const secs = String(elapsed % 60).padStart(2, '0');
  // elapsed % 60 → Remainder after removing full minutes.
  // % = modulo operator. Example: 125 % 60 = 5 (2 full minutes + 5 seconds).

  document.getElementById('sessionTime').textContent = `${mins}:${secs}`;
  // Updates the timer display. Example: "02:35"
}

// ====================================================
// SECTION 14: START SESSION
// ====================================================

async function startSession() {
  // 'async' → This function uses 'await' (for promises/asynchronous operations).
  // Camera start is async — it takes time to access hardware.

  // ---- Reset All Counters ----
  blinkCount = 0;
  gazeAlertCount = 0;
  headAlertCount = 0;
  eyeClosedFrames = 0;
  blinkDetected = false;
  gazeOffCount = 0;
  headOffCount = 0;
  lastGazeAlert = 0;
  lastHeadAlert = 0;
  alertLog = [];

  // ---- Reset UI Numbers ----
  document.getElementById('blinkCount').textContent = '0';
  document.getElementById('gazeAlerts').textContent = '0';
  document.getElementById('headAlerts').textContent = '0';
  document.getElementById('alertFeed').innerHTML = '';
  // innerHTML = '' → Clears all children from the alert feed.

  // ---- Update Buttons ----
  document.getElementById('startBtn').disabled = true;
  // .disabled = true → Adds 'disabled' attribute. Button becomes unclickable.
  document.getElementById('endBtn').disabled = false;
  // .disabled = false → Removes 'disabled'. Button becomes clickable.

  // ---- Update Status ----
  const statusText = document.getElementById('status-text');
  const statusOverlay = document.getElementById('status-overlay');
  statusText.textContent = 'Initializing...';
  statusOverlay.classList.add('active'); // Turns text teal (CSS handles this)

  // ---- Initialize MediaPipe (only first time) ----
  if (!faceMesh) initFaceMesh();
  // Only initialize if not already done (avoid re-creating model each session).
  // faceMesh is null until initFaceMesh() runs.

  // ---- Start Timer ----
  sessionStartTime = Date.now();
  timerInterval = setInterval(updateTimer, 1000);
  // setInterval → Calls updateTimer every 1000ms (1 second).
  // Returns an ID stored in timerInterval (used to stop it later).

  // ---- Start Camera ----
  camera = new Camera(video, {
    // Camera class comes from camera_utils.js CDN script.
    // First argument: the <video> element to stream webcam into.

    onFrame: async () => {
      // Called for EVERY video frame (typically 30fps).
      await faceMesh.send({ image: video });
      // .send() → Sends current video frame to FaceMesh AI model for processing.
      // 'await' → Wait for this to complete before next frame.
      // image: video → The <video> element IS the image source for this frame.
    },
    width: 640,   // Camera resolution width (pixels)
    height: 480   // Camera resolution height (pixels)
  });

  await camera.start();
  // .start() → Requests camera permission from user (browser shows popup).
  // If user denies → this throws an error.
  // 'await' → Wait for camera to fully start before continuing.

  isRunning = true;
  statusText.textContent = '● Live';
}

// ====================================================
// SECTION 15: END SESSION
// ====================================================

function endSession() {
  isRunning = false;
  // This stops the onResults callback from processing new frames.

  // ---- Stop Camera ----
  if (camera) {
    camera.stop();
    // Releases the webcam hardware. Browser stops showing camera indicator light.
    camera = null; // Clear the reference.
  }

  // ---- Stop Timer ----
  clearInterval(timerInterval);
  // clearInterval() → Stops the setInterval that was updating the timer.
  // Without this, timer would keep running in background.

  // ---- Save Session to History ----
  const sessionData = {
    id: Date.now(),
    // Unique ID using current timestamp (milliseconds).
    // Each session has a different timestamp, so unique.

    date: new Date().toLocaleString(),
    // toLocaleString() → Human readable date+time: "3/31/2026, 2:35:00 PM"

    duration: document.getElementById('sessionTime').textContent,
    // Grabs the timer display value like "05:23".

    blinks: blinkCount,
    gazeAlerts: gazeAlertCount,
    headAlerts: headAlertCount,
    totalAlerts: alertLog.length,
    // .length → Number of items in the alertLog array.

    alerts: [...alertLog]
    // [...alertLog] → Spread operator. Creates a COPY of the array.
    // Without spread, we'd store a reference. After alertLog = [] on next session,
    // the saved data would also be empty. Spread prevents this.
  };

  sessionHistory.unshift(sessionData);
  // .unshift() → Adds item to BEGINNING of array (newest first in history).
  // (Opposite of push which adds to end.)

  localStorage.setItem('sessionHistory', JSON.stringify(sessionHistory));
  // JSON.stringify() → Converts JS object/array to a JSON string.
  // localStorage can only store STRINGS.
  // localStorage.setItem(key, value) → Saves persistently in browser.
  // Persists across page refreshes, tab closes, even browser restarts!

  // ---- Update UI ----
  document.getElementById('startBtn').disabled = false;
  document.getElementById('endBtn').disabled = true;
  document.getElementById('status-text').textContent = 'Session Ended';
  document.getElementById('status-overlay').classList.remove('active');

  // ---- Clear Canvas ----
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  showToast('✅ Session saved to history!');

  // Refresh history and alerts tabs with new data
  renderHistory();
  renderAllAlerts();
}

// ====================================================
// SECTION 16: RENDER HISTORY TAB
// ====================================================

function renderHistory() {
  const historyList = document.getElementById('historyList');

  if (sessionHistory.length === 0) {
    historyList.innerHTML = `
      <p style="color: var(--text-muted); text-align:center; padding: 40px;">
        No sessions yet. Start a session to see history.
      </p>`;
    return;
  }

  historyList.innerHTML = sessionHistory.map(session => `
    <div class="history-card">
      <h4>📅 ${session.date}</h4>
      <div class="history-stats">
        <div class="history-stat">Duration: <span>${session.duration}</span></div>
        <div class="history-stat">Blinks: <span>${session.blinks}</span></div>
        <div class="history-stat">Gaze Alerts: <span>${session.gazeAlerts}</span></div>
        <div class="history-stat">Head Alerts: <span>${session.headAlerts}</span></div>
        <div class="history-stat">Total Alerts: <span>${session.totalAlerts}</span></div>
      </div>
    </div>
  `).join('');
  // .map() → Transforms each session object into an HTML string.
  // Returns a new array of HTML strings.
  // .join('') → Joins all strings into one big string (no separator).
  // Setting innerHTML to this string renders all cards at once.
}

// ====================================================
// SECTION 17: RENDER ALERTS TAB
// ====================================================

function renderAllAlerts() {
  const allAlertsDiv = document.getElementById('allAlerts');

  // Collect alerts from ALL sessions into one flat array
  const allAlerts = sessionHistory.flatMap(session =>
    session.alerts.map(alert => ({
      ...alert,              // Spread: copy all alert properties
      sessionDate: session.date  // Add session date to each alert
    }))
  );
  // .flatMap() → Like .map() but flattens one level.
  // Each session has an alerts array. flatMap turns array-of-arrays into one array.
  // Spread operator {...alert} → copies all properties of alert object.

  if (allAlerts.length === 0) {
    allAlertsDiv.innerHTML = `
      <p style="color: var(--text-muted); text-align:center; padding: 40px;">
        No alerts recorded yet.
      </p>`;
    return;
  }

  allAlertsDiv.innerHTML = allAlerts.map(alert => `
    <div class="alert-item ${alert.cssClass}">
      <span>${alert.message}</span>
      <span class="alert-time">${alert.sessionDate} - ${alert.time}</span>
    </div>
  `).join('');
}

// ====================================================
// SECTION 18: TAB SWITCHING
// ====================================================

function showTab(tabName, event) {
  // tabName → Which tab to show ('monitor', 'history', 'alerts')
  // event → The click event (used to style clicked tab button)

  // Hide ALL tab content sections
  document.querySelectorAll('.tab-content').forEach(tab => {
    tab.classList.remove('active');
    // querySelectorAll → Returns ALL elements matching CSS selector.
    // Returns a NodeList (like an array).
    // .forEach() → Loops over each element.
    // classList.remove('active') → Removes 'active' class → CSS hides it.
  });

  // Remove 'active' from ALL tab buttons
  document.querySelectorAll('.tab').forEach(tab => {
    tab.classList.remove('active');
  });

  // Show the selected tab content
  document.getElementById(tabName).classList.add('active');

  // Highlight the clicked button
  event.target.classList.add('active');
  // event.target → The element that was clicked (the button).

  // Load data if switching to those tabs
  if (tabName === 'history') renderHistory();
  if (tabName === 'alerts') renderAllAlerts();
}

// ====================================================
// SECTION 19: INITIALIZATION (runs on page load)
// ====================================================

renderHistory();
renderAllAlerts();
// These run immediately when the script loads.
// Populates history/alerts tabs with any saved data from localStorage.
// If no data yet, shows "No sessions yet" message.