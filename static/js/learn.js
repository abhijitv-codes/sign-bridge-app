/**
 * Interactive Sign Language Tutor & Self-Training Studio Logic
 * Handles real-time sign practice validation, 10-sign quiz challenges,
 * and web-based custom gesture recording for model retraining.
 */

document.addEventListener("DOMContentLoaded", () => {
    // 1. Load Catalog Data from JSON embedded in DOM
    const catalogEl = document.getElementById("catalog-data");
    const catalog = catalogEl ? JSON.parse(catalogEl.textContent) : {};
    const signNames = Object.keys(catalog);

    // Audio Chime Synthesizer using Web Audio API (Zero external assets)
    const playSuccessChime = () => {
        try {
            const ctx = new (window.AudioContext || window.webkitAudioContext)();
            const now = ctx.currentTime;
            const osc = ctx.createOscillator();
            const gain = ctx.createGain();
            osc.type = "sine";
            osc.frequency.setValueAtTime(523.25, now);       // C5
            osc.frequency.exponentialRampToValueAtTime(659.25, now + 0.1); // E5
            osc.frequency.exponentialRampToValueAtTime(783.99, now + 0.2); // G5
            gain.gain.setValueAtTime(0.3, now);
            gain.gain.exponentialRampToValueAtTime(0.01, now + 0.4);
            osc.connect(gain);
            gain.connect(ctx.destination);
            osc.start(now);
            osc.stop(now + 0.4);
        } catch (e) {
            console.log("AudioContext chime not supported");
        }
    };

    // ====================================================
    // TAB 1: INTERACTIVE PRACTICE MODE
    // ====================================================
    const practiceVideo = document.getElementById("practice-video");
    const practiceCanvas = document.getElementById("practice-canvas");
    const practicePlaceholder = document.getElementById("practice-placeholder");
    const practiceStartBtn = document.getElementById("practice-start-cam-btn");
    const practicePlaceholderBtn = document.getElementById("practice-placeholder-start-btn");
    const practiceStopBtn = document.getElementById("practice-stop-cam-btn");
    const practiceFlipBtn = document.getElementById("practice-flip-btn");
    const practiceCamStatus = document.getElementById("practice-cam-status");
    const practiceCamDot = document.getElementById("practice-cam-dot");
    const practiceLiveDetected = document.getElementById("practice-live-detected");
    const practiceLiveConf = document.getElementById("practice-live-conf");

    // Target Sign UI Elements
    const targetDisplay = document.getElementById("target-sign-display");
    const targetTitle = document.getElementById("target-sign-title");
    const targetCategoryBadge = document.getElementById("target-category-badge");
    const targetPositionText = document.getElementById("target-position-text");
    const targetTipText = document.getElementById("target-tip-text");
    const speakTargetBtn = document.getElementById("speak-target-btn");
    const prevSignBtn = document.getElementById("prev-sign-btn");
    const nextSignBtn = document.getElementById("next-sign-btn");
    const randomSignBtn = document.getElementById("random-sign-btn");
    const matchStatusBadge = document.getElementById("match-status-badge");
    const practiceHoldBar = document.getElementById("practice-hold-bar");
    const holdCountdownText = document.getElementById("hold-countdown-text");

    // Stats Elements
    const streakCounter = document.getElementById("streak-counter");
    const masteredCounter = document.getElementById("mastered-counter");
    const scoreCounter = document.getElementById("score-counter");

    // Category Buttons & Pills
    const practiceCatBtns = document.querySelectorAll(".practice-cat-btn");
    const practiceSignPills = document.querySelectorAll(".practice-sign-picker");

    // State Variables
    let currentCategory = "alphabets";
    let filteredSigns = signNames.filter(name => (catalog[name] && catalog[name].category === "Alphabet"));
    let currentSignIndex = 0;
    let currentTargetSign = filteredSigns[0] || "A";

    let streak = 0;
    let masteredSet = new Set();
    let score = 0;

    let isPracticeProcessing = false;
    let matchStartTime = 0;
    const HOLD_REQUIRED_MS = 1200; // Hold steady for 1.2s to validate
    let hasValidatedCurrent = false;

    // Camera Manager for Practice
    const practiceCam = new CameraManager(practiceVideo, practiceCanvas, practicePlaceholder);

    function updateTargetSignView(signName) {
        if (!signName || !catalog[signName]) return;
        currentTargetSign = signName;
        hasValidatedCurrent = false;
        matchStartTime = 0;
        practiceHoldBar.style.width = "0%";
        holdCountdownText.textContent = "0.0s / 1.2s";
        matchStatusBadge.textContent = "Waiting For Sign...";
        matchStatusBadge.className = "fs-xs fw-bold text-secondary";

        const info = catalog[signName];
        targetDisplay.textContent = signName;
        targetTitle.textContent = `Sign "${signName}"`;
        targetCategoryBadge.textContent = info.category || "Sign";
        targetPositionText.textContent = info.hand_position || "Position hand clearly in camera.";
        targetTipText.textContent = info.tips || "Maintain clear finger visibility.";

        // Highlight active pill
        practiceSignPills.forEach(pill => {
            if (pill.getAttribute("data-gesture") === signName) {
                pill.classList.remove("btn-outline-secondary");
                pill.classList.add("btn-primary");
            } else {
                pill.classList.remove("btn-primary");
                pill.classList.add("btn-outline-secondary");
            }
        });
    }

    function filterCategory(cat) {
        currentCategory = cat;
        if (cat === "alphabets") {
            filteredSigns = signNames.filter(n => catalog[n] && catalog[n].category === "Alphabet");
        } else if (cat === "numbers") {
            filteredSigns = signNames.filter(n => catalog[n] && catalog[n].category === "Number");
        } else {
            filteredSigns = signNames.filter(n => catalog[n] && catalog[n].category === "Phrase");
        }
        currentSignIndex = 0;
        updateTargetSignView(filteredSigns[0]);
    }

    practiceCatBtns.forEach(btn => {
        btn.addEventListener("click", () => {
            practiceCatBtns.forEach(b => {
                b.classList.remove("btn-primary");
                b.classList.add("btn-outline-primary");
            });
            btn.classList.add("btn-primary");
            btn.classList.remove("btn-outline-primary");
            filterCategory(btn.getAttribute("data-cat"));
        });
    });

    practiceSignPills.forEach(pill => {
        pill.addEventListener("click", () => {
            const chosen = pill.getAttribute("data-gesture");
            const idx = filteredSigns.indexOf(chosen);
            if (idx !== -1) currentSignIndex = idx;
            updateTargetSignView(chosen);
        });
    });

    prevSignBtn.addEventListener("click", () => {
        if (filteredSigns.length === 0) return;
        currentSignIndex = (currentSignIndex - 1 + filteredSigns.length) % filteredSigns.length;
        updateTargetSignView(filteredSigns[currentSignIndex]);
    });

    nextSignBtn.addEventListener("click", () => {
        if (filteredSigns.length === 0) return;
        currentSignIndex = (currentSignIndex + 1) % filteredSigns.length;
        updateTargetSignView(filteredSigns[currentSignIndex]);
    });

    randomSignBtn.addEventListener("click", () => {
        if (filteredSigns.length === 0) return;
        currentSignIndex = Math.floor(Math.random() * filteredSigns.length);
        updateTargetSignView(filteredSigns[currentSignIndex]);
    });

    speakTargetBtn.addEventListener("click", () => {
        if ("speechSynthesis" in window) {
            window.speechSynthesis.cancel();
            const utterance = new SpeechSynthesisUtterance(currentTargetSign);
            utterance.rate = 0.9;
            window.speechSynthesis.speak(utterance);
        }
    });

    // Start / Stop Practice Camera
    const startPracticeCam = async () => {
        const ok = await practiceCam.start();
        if (ok) {
            practiceStartBtn.classList.add("d-none");
            practiceStopBtn.classList.remove("d-none");
            practiceCamStatus.textContent = "Camera Active";
            practiceCamDot.classList.add("online");
            startPracticeLoop();
        }
    };

    const stopPracticeCam = () => {
        practiceCam.stop();
        practiceStartBtn.classList.remove("d-none");
        practiceStopBtn.classList.add("d-none");
        practiceCamStatus.textContent = "Camera Inactive";
        practiceCamDot.classList.remove("online");
        isPracticeProcessing = false;
    };

    practiceStartBtn.addEventListener("click", startPracticeCam);
    practicePlaceholderBtn.addEventListener("click", startPracticeCam);
    practiceStopBtn.addEventListener("click", stopPracticeCam);
    practiceFlipBtn.addEventListener("click", () => practiceCam.flipCamera());

    // Practice Inference Loop
    async function startPracticeLoop() {
        if (isPracticeProcessing) return;
        isPracticeProcessing = true;

        while (practiceCam.isActive) {
            const frameData = practiceCam.captureBase64Frame(0.65);
            if (!frameData) {
                await new Promise(r => setTimeout(r, 60));
                continue;
            }

            try {
                const response = await fetch("/api/predict", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ frame: frameData, threshold: 0.65 })
                });

                if (response.ok) {
                    const result = await response.json();
                    handlePracticeInference(result);
                }
            } catch (err) {
                console.error("Practice frame error:", err);
            }

            // Yield frame timing (~15 FPS)
            await new Promise(r => setTimeout(r, 65));
        }
    }

    function handlePracticeInference(result) {
        // Draw landmarks
        if (result.hand_detected && result.landmarks) {
            practiceCam.drawLandmarks(result.landmarks, result.bounding_box);
        } else {
            practiceCam.clearCanvas();
        }

        const detected = result.gesture || result.raw_gesture || null;
        const conf = result.confidence || 0;

        practiceLiveDetected.textContent = detected || "No Hand";
        practiceLiveConf.textContent = `${Math.round(conf * 100)}%`;

        if (hasValidatedCurrent) return;

        // Compare against target
        const now = Date.now();
        const isMatch = detected && (detected.toLowerCase() === currentTargetSign.toLowerCase());

        if (isMatch) {
            if (!matchStartTime) matchStartTime = now;
            const elapsed = now - matchStartTime;
            const pct = Math.min(100, Math.round((elapsed / HOLD_REQUIRED_MS) * 100));

            practiceHoldBar.style.width = `${pct}%`;
            practiceHoldBar.className = "progress-bar bg-success progress-bar-striped progress-bar-animated";
            holdCountdownText.textContent = `${(elapsed / 1000).toFixed(1)}s / 1.2s`;
            matchStatusBadge.textContent = "Matching! Keep Holding Steady...";
            matchStatusBadge.className = "fs-xs fw-bold text-success animate-pulse";

            if (elapsed >= HOLD_REQUIRED_MS) {
                // SUCCESS! Validated sign!
                hasValidatedCurrent = true;
                matchStatusBadge.textContent = "Verified! Great Job! 🎉";
                playSuccessChime();

                streak += 1;
                streakCounter.textContent = `${streak} 🔥`;
                score += 100;
                scoreCounter.textContent = `${score} XP`;

                if (!masteredSet.has(currentTargetSign)) {
                    masteredSet.add(currentTargetSign);
                    masteredCounter.textContent = masteredSet.size;
                }

                // Auto-advance to next sign after celebration pause
                setTimeout(() => {
                    nextSignBtn.click();
                }, 1400);
            }
        } else {
            matchStartTime = 0;
            practiceHoldBar.style.width = "0%";
            practiceHoldBar.className = "progress-bar bg-primary";
            holdCountdownText.textContent = "0.0s / 1.2s";

            if (detected) {
                matchStatusBadge.textContent = `Showing "${detected}" - Adjust to "${currentTargetSign}"`;
                matchStatusBadge.className = "fs-xs fw-bold text-warning";
            } else {
                matchStatusBadge.textContent = "Position hand in camera frame";
                matchStatusBadge.className = "fs-xs fw-bold text-secondary";
            }
        }
    }

    // Initialize first sign
    filterCategory("alphabets");

    // ====================================================
    // TAB 2: SIGN QUIZ CHALLENGE MODE
    // ====================================================
    const quizIntroCard = document.getElementById("quiz-intro-card");
    const quizActiveCard = document.getElementById("quiz-active-card");
    const quizResultCard = document.getElementById("quiz-result-card");
    const startQuizBtn = document.getElementById("start-quiz-btn");
    const skipQuizBtn = document.getElementById("skip-quiz-question-btn");
    const retakeQuizBtn = document.getElementById("retake-quiz-btn");

    const quizCurrentNum = document.getElementById("quiz-current-num");
    const quizTimeSec = document.getElementById("quiz-time-sec");
    const quizProgressBar = document.getElementById("quiz-progress-bar");
    const quizTargetSign = document.getElementById("quiz-target-sign");
    const quizTargetCategory = document.getElementById("quiz-target-category");
    const quizLiveDetected = document.getElementById("quiz-live-detected");
    const quizFinalScore = document.getElementById("quiz-final-score");
    const quizFinalGrade = document.getElementById("quiz-final-grade");

    let quizQuestions = [];
    let quizCurrentIdx = 0;
    let quizScore = 0;
    let quizTimerId = null;
    let quizSecondsLeft = 15;
    let isQuizActive = false;

    startQuizBtn.addEventListener("click", () => {
        if (!practiceCam.isActive) {
            alert("Please activate the camera on the Interactive Practice tab first to begin the live quiz!");
            return;
        }

        // Generate 10 randomized signs
        const shuffled = [...signNames].sort(() => 0.5 - Math.random());
        quizQuestions = shuffled.slice(0, 10);
        quizCurrentIdx = 0;
        quizScore = 0;
        isQuizActive = true;

        quizIntroCard.classList.add("d-none");
        quizResultCard.classList.add("d-none");
        quizActiveCard.classList.remove("d-none");

        loadQuizQuestion();
    });

    function loadQuizQuestion() {
        if (quizCurrentIdx >= quizQuestions.length) {
            finishQuiz();
            return;
        }

        const target = quizQuestions[quizCurrentIdx];
        const info = catalog[target] || {};

        quizCurrentNum.textContent = quizCurrentIdx + 1;
        quizProgressBar.style.width = `${((quizCurrentIdx + 1) / 10) * 100}%`;
        quizTargetSign.textContent = target;
        quizTargetCategory.textContent = info.category || "ASL Sign";

        quizSecondsLeft = 15;
        quizTimeSec.textContent = quizSecondsLeft;

        clearInterval(quizTimerId);
        quizTimerId = setInterval(() => {
            quizSecondsLeft -= 1;
            quizTimeSec.textContent = quizSecondsLeft;
            if (quizSecondsLeft <= 0) {
                clearInterval(quizTimerId);
                // Time up for this question
                quizCurrentIdx++;
                loadQuizQuestion();
            }
        }, 1000);
    }

    skipQuizBtn.addEventListener("click", () => {
        clearInterval(quizTimerId);
        quizCurrentIdx++;
        loadQuizQuestion();
    });

    retakeQuizBtn.addEventListener("click", () => {
        startQuizBtn.click();
    });

    function finishQuiz() {
        clearInterval(quizTimerId);
        isQuizActive = false;
        quizActiveCard.classList.add("d-none");
        quizResultCard.classList.remove("d-none");

        quizFinalScore.textContent = `${quizScore} / 10`;
        if (quizScore >= 9) {
            quizFinalGrade.textContent = "Sign Master 🏆";
        } else if (quizScore >= 7) {
            quizFinalGrade.textContent = "Proficient 👍";
        } else if (quizScore >= 5) {
            quizFinalGrade.textContent = "Intermediate 📘";
        } else {
            quizFinalGrade.textContent = "Beginner 🌱";
        }
    }

    // ====================================================
    // TAB 3: SELF-TRAINING & DATA RECORDER
    // ====================================================
    const recordVideo = document.getElementById("record-video");
    const recordCanvas = document.getElementById("record-canvas");
    const recordPlaceholder = document.getElementById("record-placeholder");
    const recordPreviewBtn = document.getElementById("record-preview-cam-btn");
    const startRecordBtn = document.getElementById("start-record-btn");
    const retrainModelBtn = document.getElementById("retrain-model-btn");
    const retrainStatusText = document.getElementById("retrain-status-text");
    const recordGestureSelect = document.getElementById("record-gesture-select");
    const recordSamplesCount = document.getElementById("record-samples-count");
    const recordStatusBadge = document.getElementById("record-status-badge");
    const recordCountdownOverlay = document.getElementById("record-countdown-overlay");
    const recordCountdownNumber = document.getElementById("record-countdown-number");
    const recordedTally = document.getElementById("recorded-samples-tally");

    const recordCam = new CameraManager(recordVideo, recordCanvas, recordPlaceholder);

    recordPreviewBtn.addEventListener("click", async () => {
        await recordCam.start();
        recordStatusBadge.textContent = "Camera Ready";
        recordStatusBadge.className = "badge bg-success-subtle text-success fs-xxs";
    });

    startRecordBtn.addEventListener("click", async () => {
        const gesture = recordGestureSelect.value;
        const targetFrames = parseInt(recordSamplesCount.value, 10) || 35;

        if (!recordCam.isActive) {
            const ok = await recordCam.start();
            if (!ok) {
                alert("Please grant camera permission to record gestures.");
                return;
            }
        }

        startRecordBtn.disabled = true;
        recordStatusBadge.textContent = "Countdown...";
        recordStatusBadge.className = "badge bg-warning-subtle text-warning fs-xxs";

        // 3-2-1 Countdown
        recordCountdownOverlay.classList.remove("d-none");
        recordCountdownOverlay.classList.add("d-flex");

        for (let i = 3; i >= 1; i--) {
            recordCountdownNumber.textContent = i;
            await new Promise(r => setTimeout(r, 900));
        }

        recordCountdownOverlay.classList.remove("d-flex");
        recordCountdownOverlay.classList.add("d-none");
        recordStatusBadge.textContent = `Recording ${targetFrames} frames...`;
        recordStatusBadge.className = "badge bg-danger text-white fs-xxs animate-pulse";

        // Collect frames
        const capturedFrames = [];
        for (let f = 0; f < targetFrames; f++) {
            const b64 = recordCam.captureBase64Frame(0.7);
            if (b64) capturedFrames.push(b64);
            await new Promise(r => setTimeout(r, 65));
        }

        recordStatusBadge.textContent = "Extracting landmarks...";
        recordStatusBadge.className = "badge bg-info text-white fs-xxs";

        try {
            const response = await fetch("/api/record_samples", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    label: gesture,
                    frames: capturedFrames
                })
            });

            const data = await response.json();
            if (data.success) {
                playSuccessChime();
                alert(`Captured ${data.recorded_count} valid hand landmark samples for "${gesture}"!\nTotal samples for this gesture: ${data.total_for_class}`);
                updateWebcamStats();
            } else {
                alert(`Recording notice: ${data.error || "No landmarks extracted."}`);
            }
        } catch (err) {
            alert("Error sending frames to server: " + err);
        } finally {
            startRecordBtn.disabled = false;
            recordStatusBadge.textContent = "Standby";
            recordStatusBadge.className = "badge bg-secondary-subtle text-light fs-xxs";
        }
    });

    async function updateWebcamStats() {
        try {
            const res = await fetch("/api/webcam_stats");
            const data = await res.json();
            if (data.success && data.counts) {
                let html = "";
                for (const [lbl, cnt] of Object.entries(data.counts)) {
                    html += `<span class="badge bg-white text-navy border py-2 px-3 fs-xs"><strong>${lbl}</strong>: <span class="text-primary">${cnt} samples</span></span>`;
                }
                recordedTally.innerHTML = html || '<span class="text-muted fs-xs">No webcam samples yet.</span>';
            }
        } catch (e) {
            console.warn("Could not refresh webcam stats:", e);
        }
    }

    // Retrain Model Trigger
    retrainModelBtn.addEventListener("click", async () => {
        if (!confirm("Start background retraining with your recorded hand gestures? The CNN model will update automatically.")) {
            return;
        }

        retrainModelBtn.disabled = true;
        retrainStatusText.textContent = "Retraining CNN model in background... (15-30s)";
        retrainStatusText.className = "fs-xxs text-warning mt-2 text-center animate-pulse";

        try {
            const res = await fetch("/api/retrain", { method: "POST" });
            const data = await res.json();
            if (data.success) {
                alert("Model retraining initiated in the background! The system will update automatically.");
            } else {
                alert("Retraining failed: " + data.message);
            }
        } catch (e) {
            alert("Error initiating retraining: " + e);
        } finally {
            setTimeout(() => {
                retrainModelBtn.disabled = false;
                retrainStatusText.textContent = "Model updates live without restarting the server.";
                retrainStatusText.className = "fs-xxs text-muted mt-2 text-center";
            }, 6000);
        }
    });
});
