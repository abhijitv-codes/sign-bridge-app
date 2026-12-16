/**
 * Master Translator Application Logic
 * Coordinates webcam frame extraction, backend inference API calls,
 * temporal smoothing, smart fingerspelling & sentence assembly, and Text-to-Speech audio.
 */

document.addEventListener("DOMContentLoaded", () => {
    // DOM Elements - Camera
    const video = document.getElementById("webcam-video");
    const canvas = document.getElementById("overlay-canvas");
    const annotatedImg = document.getElementById("annotated-preview-img");
    const placeholder = document.getElementById("camera-placeholder");
    const startCamBtn = document.getElementById("start-camera-btn");
    const startCamPlaceholderBtn = document.getElementById("start-camera-placeholder-btn");
    const stopCamBtn = document.getElementById("stop-camera-btn");
    const cameraSelect = document.getElementById("camera-select");
    const flipCamBtn = document.getElementById("flip-camera-btn");
    const toggleStreamModeBtn = document.getElementById("toggle-stream-mode-btn");

    // Telemetry & Status
    const cameraStatusDot = document.getElementById("camera-status-dot");
    const cameraStatusText = document.getElementById("camera-status-text");
    const fpsCounter = document.getElementById("fps-counter");
    const latencyCounter = document.getElementById("latency-counter");
    const detectionHud = document.getElementById("detection-hud");
    const hudHandDot = document.getElementById("hud-hand-dot");
    const hudHandStatus = document.getElementById("hud-hand-status");

    // Recognition Display
    const gestureDisplayBox = document.querySelector(".gesture-display-box");
    const detectedGestureText = document.getElementById("detected-gesture-text");
    const gestureStatusSubtext = document.getElementById("gesture-status-subtext");
    const gestureStateBadge = document.getElementById("gesture-state-badge");
    const gestureCategoryBadge = document.getElementById("gesture-category-badge");
    const confidenceScoreText = document.getElementById("confidence-score-text");
    const confidenceProgressBar = document.getElementById("confidence-progress-bar");
    const probabilitiesContainer = document.getElementById("probabilities-container");

    // Settings
    const thresholdSlider = document.getElementById("threshold-slider");
    const thresholdVal = document.getElementById("threshold-val");
    const bufferSlider = document.getElementById("buffer-slider");
    const bufferVal = document.getElementById("buffer-val");
    const autoAppendToggle = document.getElementById("auto-append-toggle");

    // Sentence Controls
    const sentenceOutput = document.getElementById("sentence-output");
    const addGestureBtn = document.getElementById("add-gesture-btn");
    const spaceBtn = document.getElementById("space-btn");
    const punctuationButtons = document.querySelectorAll(".punctuation-btn");
    const quickTextInsertButtons = document.querySelectorAll(".quick-text-insert");
    const backspaceBtn = document.getElementById("backspace-btn");
    const clearSentenceBtn = document.getElementById("clear-sentence-btn");
    const copyTextBtn = document.getElementById("copy-text-btn");
    const wordCount = document.getElementById("word-count");
    const charCount = document.getElementById("char-count");
    const sentenceStatus = document.getElementById("sentence-status");

    // Speech Controls
    const speakBtn = document.getElementById("speak-btn");
    const pauseSpeechBtn = document.getElementById("pause-speech-btn");
    const resumeSpeechBtn = document.getElementById("resume-speech-btn");
    const stopSpeechBtn = document.getElementById("stop-speech-btn");
    const voiceSelect = document.getElementById("voice-select");
    const speechRateSlider = document.getElementById("speech-rate-slider");
    const rateVal = document.getElementById("rate-val");
    const speechPitchSlider = document.getElementById("speech-pitch-slider");
    const pitchVal = document.getElementById("pitch-val");

    // Category Filter Buttons
    const categoryFilterBtns = document.querySelectorAll(".category-filter-btn");
    const quickPills = document.querySelectorAll(".gesture-quick-pill");

    // Recognition Mode Switcher (Isolates Fingerspelling vs Phrases to prevent collisions)
    const modeSelectorBtns = document.querySelectorAll(".mode-selector-btn");
    const activeModeLabel = document.getElementById("active-mode-label");
    const modeHelpText = document.getElementById("mode-help-text");
    let currentMode = "alphanumeric"; // Default to Fingerspelling (A-Z & 0-9) so letters never clash with phrases

    // Toast
    const toastEl = document.getElementById("live-toast");
    const toastMsg = document.getElementById("toast-message");
    const toast = toastEl ? new bootstrap.Toast(toastEl, { delay: 2500 }) : null;

    // Subsystems
    const camera = new CameraManager(video, canvas, placeholder);
    const speech = new SpeechEngine();

    // State
    let isProcessing = false;
    let inferenceLoopId = null;
    let showServerStream = false;
    let currentStableGesture = null;
    let gestureHoldStartTime = 0;
    let lastAppendedGesture = null;
    let lastAppendTimestamp = 0;
    const AUTO_APPEND_HOLD_MS = 1000; // Hold steady for 1.0s to auto-append

    // FPS & Latency Tracker
    let frameCount = 0;
    let lastFpsUpdate = performance.now();

    // Initialize UI
    camera.enumerateCameras(cameraSelect);
    speech.populateVoiceSelect(voiceSelect);

    function showToast(msg) {
        if (toast && toastMsg) {
            toastMsg.textContent = msg;
            toast.show();
        }
    }

    // ==========================================
    // CAMERA CONTROLS
    // ==========================================

    async function handleStartCamera() {
        const devId = cameraSelect.value || null;
        startCamBtn.disabled = true;
        startCamBtn.innerHTML = '<span class="spinner-border spinner-border-sm me-1"></span> Starting...';

        const res = await camera.startCamera(devId);
        startCamBtn.disabled = false;
        startCamBtn.innerHTML = '<i class="bi bi-camera-video-fill"></i> Start Camera';

        if (res.success) {
            startCamBtn.disabled = true;
            stopCamBtn.disabled = false;
            cameraStatusDot.classList.add("active");
            cameraStatusText.textContent = "Camera Streaming";
            detectionHud.classList.remove("d-none");
            showToast("Webcam connected successfully.");
            startInferenceLoop();
        } else {
            alert(res.error);
        }
    }

    function handleStopCamera() {
        stopInferenceLoop();
        camera.stopCamera();
        startCamBtn.disabled = false;
        stopCamBtn.disabled = true;
        cameraStatusDot.classList.remove("active");
        cameraStatusText.textContent = "Camera Idle";
        detectionHud.classList.add("d-none");
        fpsCounter.textContent = "0 FPS";
        latencyCounter.textContent = "0 ms";

        resetRecognitionView();
        showToast("Webcam stopped.");
    }

    startCamBtn.addEventListener("click", handleStartCamera);
    if (startCamPlaceholderBtn) {
        startCamPlaceholderBtn.addEventListener("click", handleStartCamera);
    }
    stopCamBtn.addEventListener("click", handleStopCamera);

    cameraSelect.addEventListener("change", () => {
        if (camera.isStreaming) {
            handleStartCamera();
        }
    });

    flipCamBtn.addEventListener("click", () => {
        const mirrored = camera.toggleMirror();
        showToast(mirrored ? "Camera mirrored (Selfie view)" : "Camera unmirrored");
    });

    toggleStreamModeBtn.addEventListener("click", () => {
        showServerStream = !showServerStream;
        if (showServerStream) {
            annotatedImg.classList.remove("d-none");
            canvas.classList.add("d-none");
            toggleStreamModeBtn.classList.replace("btn-outline-primary", "btn-primary");
            toggleStreamModeBtn.innerHTML = '<i class="bi bi-image"></i> Server Stream';
        } else {
            annotatedImg.classList.add("d-none");
            canvas.classList.remove("d-none");
            toggleStreamModeBtn.classList.replace("btn-primary", "btn-outline-primary");
            toggleStreamModeBtn.innerHTML = '<i class="bi bi-layers"></i> Overlay';
        }
    });

    // ==========================================
    // REAL-TIME INFERENCE LOOP
    // ==========================================

    function startInferenceLoop() {
        if (inferenceLoopId) clearInterval(inferenceLoopId);
        inferenceLoopId = setInterval(processFrameStep, 90);
    }

    function stopInferenceLoop() {
        if (inferenceLoopId) {
            clearInterval(inferenceLoopId);
            inferenceLoopId = null;
        }
        isProcessing = false;
    }

    async function processFrameStep() {
        if (!camera.isStreaming || isProcessing) return;

        const frameData = camera.captureFrameDataUri(0.80);
        if (!frameData) return;

        isProcessing = true;
        const threshold = parseFloat(thresholdSlider.value) / 100.0;
        const startTime = performance.now();

        try {
            const resp = await fetch("/api/predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    frame: frameData,
                    threshold: threshold,
                    mode: currentMode
                })
            });

            const result = await resp.json();
            const latency = Math.round(performance.now() - startTime);

            latencyCounter.textContent = `${latency} ms`;
            updateFps();

            if (result.success) {
                handleInferenceSuccess(result);
            }
        } catch (err) {
            console.error("Inference request failed:", err);
        } finally {
            isProcessing = false;
        }
    }

    function updateFps() {
        frameCount++;
        const now = performance.now();
        if (now - lastFpsUpdate >= 1000) {
            const fps = Math.round((frameCount * 1000) / (now - lastFpsUpdate));
            fpsCounter.textContent = `${fps} FPS`;
            frameCount = 0;
            lastFpsUpdate = now;
        }
    }

    function handleInferenceSuccess(result) {
        if (!result.hand_detected) {
            hudHandDot.className = "status-dot offline";
            hudHandStatus.textContent = "No hand in frame";
            camera.clearCanvas();
            resetRecognitionView("No Hand Detected");
            currentStableGesture = null;
            gestureHoldStartTime = 0;
            return;
        }

        hudHandDot.className = "status-dot online";
        hudHandStatus.textContent = "Hand Tracked (21 joints)";

        if (showServerStream && result.annotated_frame) {
            annotatedImg.src = result.annotated_frame;
        } else if (result.landmarks) {
            camera.drawLandmarks(result.landmarks);
        }

        const confPercent = Math.round((result.confidence || 0) * 100);
        confidenceScoreText.textContent = `${confPercent}%`;
        confidenceProgressBar.style.width = `${confPercent}%`;

        if (confPercent >= 80) {
            confidenceProgressBar.className = "progress-bar bg-success";
        } else if (confPercent >= 60) {
            confidenceProgressBar.className = "progress-bar bg-primary";
        } else {
            confidenceProgressBar.className = "progress-bar bg-warning";
        }

        // Category Badge
        if (result.category && gestureCategoryBadge) {
            gestureCategoryBadge.classList.remove("d-none");
            gestureCategoryBadge.textContent = result.category;
            if (result.category === "Alphabet") {
                gestureCategoryBadge.className = "badge bg-primary-subtle text-primary border border-primary-subtle fs-xxs";
            } else if (result.category === "Number") {
                gestureCategoryBadge.className = "badge bg-info-subtle text-dark border border-info-subtle fs-xxs";
            } else {
                gestureCategoryBadge.className = "badge bg-success-subtle text-success border border-success-subtle fs-xxs";
            }
        }

        if (result.gesture) {
            detectedGestureText.textContent = result.gesture;
            gestureDisplayBox.classList.add("active-detected");

            if (result.is_stable) {
                gestureStateBadge.className = "badge bg-success text-white fs-xs";
                gestureStateBadge.innerHTML = '<i class="bi bi-shield-check me-1"></i> Stable Sign';
                gestureStatusSubtext.textContent = `Confidence: ${confPercent}% • Ready to append`;

                handleAutoAppend(result.gesture, result.category);
            } else {
                gestureStateBadge.className = "badge bg-info text-white fs-xs";
                gestureStateBadge.innerHTML = '<i class="bi bi-hourglass-split me-1"></i> Stabilizing...';
                gestureStatusSubtext.textContent = `Identifying: ${result.gesture} (${confPercent}%)`;
                currentStableGesture = null;
                gestureHoldStartTime = 0;
            }
        } else if (result.raw_gesture) {
            detectedGestureText.textContent = result.raw_gesture;
            gestureDisplayBox.classList.remove("active-detected");
            gestureStateBadge.className = "badge bg-warning text-dark fs-xs";
            gestureStateBadge.textContent = "Below Threshold";
            gestureStatusSubtext.textContent = `Low confidence (${confPercent}%). Hold hand steady.`;
            currentStableGesture = null;
            gestureHoldStartTime = 0;
        } else {
            resetRecognitionView("Analyzing Hand...");
        }

        updateProbabilityBars(result.probabilities);
    }

    function resetRecognitionView(statusMessage = "Position hand in camera frame") {
        detectedGestureText.textContent = "---";
        gestureDisplayBox.classList.remove("active-detected");
        gestureStateBadge.className = "badge bg-secondary-subtle text-secondary fs-xs";
        gestureStateBadge.textContent = "Waiting For Input";
        gestureStatusSubtext.textContent = statusMessage;
        confidenceScoreText.textContent = "0%";
        confidenceProgressBar.style.width = "0%";
        if (gestureCategoryBadge) gestureCategoryBadge.classList.add("d-none");
    }

    function updateProbabilityBars(probs) {
        if (!probs || Object.keys(probs).length === 0) return;

        const sorted = Object.entries(probs)
            .sort((a, b) => b[1] - a[1])
            .slice(0, 3);

        probabilitiesContainer.innerHTML = sorted.map(([cls, val]) => {
            const pct = Math.round(val * 100);
            return `
                <div class="prob-item">
                    <div class="d-flex justify-content-between prob-label mb-1">
                        <span>${cls}</span>
                        <span>${pct}%</span>
                    </div>
                    <div class="prob-bar-track">
                        <div class="prob-bar-fill" style="width: ${pct}%"></div>
                    </div>
                </div>
            `;
        }).join("");
    }

    // ==========================================
    // SMART SENTENCE & FINGER-SPELLING BUILDER
    // ==========================================

    function handleAutoAppend(gesture, category) {
        if (!autoAppendToggle.checked) return;

        const now = Date.now();
        if (currentStableGesture !== gesture) {
            currentStableGesture = gesture;
            gestureHoldStartTime = now;
            return;
        }

        const elapsed = now - gestureHoldStartTime;
        if (elapsed >= AUTO_APPEND_HOLD_MS) {
            if (gesture !== lastAppendedGesture || (now - lastAppendTimestamp > 2200)) {
                appendGestureToSentence(gesture, category);
                lastAppendedGesture = gesture;
                lastAppendTimestamp = now;
                currentStableGesture = null;
                gestureHoldStartTime = 0;
            }
        }
    }

    function appendGestureToSentence(gesture, category) {
        if (!gesture || gesture === "---") return;

        const currentText = sentenceOutput.value;
        const isSingleChar = gesture.length === 1; // Letter or Number (fingerspelling)
        let newText = currentText;

        if (isSingleChar) {
            // Letters & Numbers append directly to the current word
            newText += gesture;
        } else {
            // Words/Phrases append with a space boundary
            if (newText.length > 0 && !newText.endsWith(" ")) {
                newText += " " + gesture + " ";
            } else {
                newText += gesture + " ";
            }
        }

        sentenceOutput.value = newText;
        updateSentenceStats();
        showToast(`Appended: "${gesture}"`);
    }

    function updateSentenceStats() {
        const text = sentenceOutput.value.trim();
        const words = text ? text.split(/\s+/).length : 0;
        wordCount.textContent = words;
        charCount.textContent = sentenceOutput.value.length;
        sentenceStatus.textContent = words > 0 ? "Assembling" : "Ready";
    }

    addGestureBtn.addEventListener("click", () => {
        const gesture = detectedGestureText.textContent.trim();
        if (gesture && gesture !== "---") {
            appendGestureToSentence(gesture);
        } else {
            showToast("No active gesture to add.");
        }
    });

    spaceBtn.addEventListener("click", () => {
        sentenceOutput.value += " ";
        updateSentenceStats();
    });

    punctuationButtons.forEach(button => {
        button.addEventListener("click", () => {
            const text = sentenceOutput.value.replace(/\s+$/, "");
            if (!text) {
                showToast("Add text before punctuation.");
                return;
            }
            const baseText = text.replace(/[.,!?]+$/, "");
            sentenceOutput.value = `${baseText}${button.dataset.punctuation} `;
            updateSentenceStats();
        });
    });

    quickTextInsertButtons.forEach(button => {
        button.addEventListener("click", () => {
            const text = button.dataset.insertText;
            const currentText = sentenceOutput.value;
            const separator = currentText && !/\s$/.test(currentText) ? " " : "";
            sentenceOutput.value = `${currentText}${separator}${text} `;
            updateSentenceStats();
            showToast(`Added: "${text}"`);
        });
    });

    backspaceBtn.addEventListener("click", () => {
        const text = sentenceOutput.value;
        if (!text) return;
        // If ends with space, remove it; else remove last character or word
        sentenceOutput.value = text.slice(0, -1);
        updateSentenceStats();
    });

    clearSentenceBtn.addEventListener("click", () => {
        sentenceOutput.value = "";
        updateSentenceStats();
        showToast("Cleared text.");
    });

    copyTextBtn.addEventListener("click", async () => {
        const text = sentenceOutput.value.trim();
        if (!text) {
            showToast("Nothing to copy!");
            return;
        }
        try {
            await navigator.clipboard.writeText(text);
            showToast("Copied to clipboard!");
        } catch {
            sentenceOutput.select();
            document.execCommand("copy");
            showToast("Copied to clipboard!");
        }
    });

    // Quick Gesture Pills click-to-append
    quickPills.forEach(pill => {
        pill.addEventListener("click", () => {
            const g = pill.getAttribute("data-gesture");
            const cat = pill.getAttribute("data-category");
            appendGestureToSentence(g, cat);
        });
    });

    // Category Filter Buttons in Drawer
    categoryFilterBtns.forEach(btn => {
        btn.addEventListener("click", () => {
            categoryFilterBtns.forEach(b => b.classList.remove("active", "btn-primary"));
            categoryFilterBtns.forEach(b => b.classList.add("btn-outline-primary"));
            btn.classList.add("active", "btn-primary");
            btn.classList.remove("btn-outline-primary");

            const targetCategory = btn.getAttribute("data-category");
            quickPills.forEach(pill => {
                const pillCat = pill.getAttribute("data-category");
                if (targetCategory === "all" || pillCat === targetCategory) {
                    pill.classList.remove("d-none");
                } else {
                    pill.classList.add("d-none");
                }
            });
        });
    });

    // Recognition Mode Switcher Controls
    function setRecognitionMode(mode) {
        currentMode = mode;
        modeSelectorBtns.forEach(btn => {
            const btnMode = btn.getAttribute("data-mode");
            if (btnMode === mode) {
                btn.classList.add("active", "btn-primary");
                btn.classList.remove("btn-outline-primary");
            } else {
                btn.classList.remove("active", "btn-primary");
                btn.classList.add("btn-outline-primary");
            }
        });

        if (activeModeLabel && modeHelpText) {
            if (mode === "alphanumeric") {
                activeModeLabel.innerHTML = '<i class="bi bi-shield-check me-1"></i> A-Z & 0-9 Mode';
                activeModeLabel.className = "badge bg-primary-subtle text-primary border border-primary-subtle fs-xxs";
                modeHelpText.innerHTML = '<i class="bi bi-info-circle text-primary"></i> <span>Letters & digits isolated: phrases will not interrupt your spelling.</span>';
                showToast("Recognition Mode: A-Z & 0-9 (Fingerspelling)");
            } else if (mode === "phrases") {
                activeModeLabel.innerHTML = '<i class="bi bi-chat-dots me-1"></i> Phrases Only';
                activeModeLabel.className = "badge bg-success-subtle text-success border border-success-subtle fs-xxs";
                modeHelpText.innerHTML = '<i class="bi bi-info-circle text-success"></i> <span>Conversational phrases mode: Thank You, Hello, Bye, Help, etc.</span>';
                showToast("Recognition Mode: Phrases Only");
            } else {
                activeModeLabel.innerHTML = '<i class="bi bi-grid me-1"></i> All Signs (43)';
                activeModeLabel.className = "badge bg-secondary-subtle text-secondary border border-secondary-subtle fs-xxs";
                modeHelpText.innerHTML = '<i class="bi bi-info-circle text-secondary"></i> <span>Hybrid mode: all 43 classes active.</span>';
                showToast("Recognition Mode: All 43 Signs Active");
            }
        }

        // Visual dimming on pills not in current active mode
        quickPills.forEach(pill => {
            const pillCat = pill.getAttribute("data-category");
            if (mode === "alphanumeric") {
                pill.style.opacity = (pillCat === "alphabets" || pillCat === "numbers") ? "1.0" : "0.35";
            } else if (mode === "phrases") {
                pill.style.opacity = (pillCat === "phrases") ? "1.0" : "0.35";
            } else {
                pill.style.opacity = "1.0";
            }
        });
    }

    modeSelectorBtns.forEach(btn => {
        btn.addEventListener("click", () => {
            const mode = btn.getAttribute("data-mode");
            setRecognitionMode(mode);
        });
    });

    // Set initial mode
    setRecognitionMode("alphanumeric");

    sentenceOutput.addEventListener("input", updateSentenceStats);

    // ==========================================
    // TEXT-TO-SPEECH (TTS) CONTROLS
    // ==========================================

    speakBtn.addEventListener("click", () => {
        const text = sentenceOutput.value.trim();
        if (!text) {
            showToast("Text is empty. Spell or form words to speak.");
            return;
        }

        speech.speak(text);
    });

    pauseSpeechBtn.addEventListener("click", () => {
        speech.pause();
        showToast("Speech paused.");
    });

    resumeSpeechBtn.addEventListener("click", () => {
        speech.resume();
        showToast("Speech resumed.");
    });

    stopSpeechBtn.addEventListener("click", () => {
        speech.stop();
        showToast("Speech stopped.");
    });

    speechRateSlider.addEventListener("input", (e) => {
        const val = parseFloat(e.target.value);
        speech.rate = val;
        rateVal.textContent = `${val.toFixed(1)}x`;
    });

    speechPitchSlider.addEventListener("input", (e) => {
        const val = parseFloat(e.target.value);
        speech.pitch = val;
        pitchVal.textContent = val.toFixed(1);
    });

    speech.onStartCallback = () => {
        speakBtn.classList.replace("btn-success", "btn-warning");
        speakBtn.innerHTML = '<span class="spinner-grow spinner-grow-sm me-2"></span> Speaking...';
    };

    speech.onEndCallback = () => {
        speakBtn.classList.replace("btn-warning", "btn-success");
        speakBtn.innerHTML = '<i class="bi bi-play-fill fs-5"></i> <span class="fw-semibold">Speak Text</span>';
    };

    thresholdSlider.addEventListener("input", (e) => {
        thresholdVal.textContent = `${e.target.value}%`;
    });

    bufferSlider.addEventListener("input", (e) => {
        bufferVal.textContent = `${e.target.value} Frames`;
    });

    // Keyboard Shortcuts
    document.addEventListener("keydown", (e) => {
        if (document.activeElement === sentenceOutput) return;

        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            speakBtn.click();
        } else if (e.code === "Space") {
            e.preventDefault();
            spaceBtn.click();
        } else if (e.key === "Backspace") {
            e.preventDefault();
            backspaceBtn.click();
        }
    });
});
