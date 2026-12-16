/**
 * Camera & Video Management Module
 * Handles getUserMedia stream, camera selection, mirror flipping,
 * frame extraction, and real-time landmark canvas rendering.
 */

class CameraManager {
    constructor(videoElement, canvasElement, placeholderElement) {
        this.video = videoElement;
        this.canvas = canvasElement;
        this.ctx = canvasElement.getContext("2d");
        this.placeholder = placeholderElement;

        this.stream = null;
        this.isStreaming = false;
        this.isMirrored = true;
        this.selectedDeviceId = null;

        // Hidden canvas used for high-performance frame extraction
        this.captureCanvas = document.createElement("canvas");
        this.captureCtx = this.captureCanvas.getContext("2d");

        // Standard 21 Hand Landmark skeletal connections
        this.handConnections = [
            // Palm base
            [0, 1], [0, 5], [5, 9], [9, 13], [13, 17], [0, 17],
            // Thumb
            [1, 2], [2, 3], [3, 4],
            // Index
            [5, 6], [6, 7], [7, 8],
            // Middle
            [9, 10], [10, 11], [11, 12],
            // Ring
            [13, 14], [14, 15], [15, 16],
            // Pinky
            [17, 18], [18, 19], [19, 20]
        ];

        this.initEventListeners();
    }

    get isActive() {
        return this.isStreaming;
    }

    initEventListeners() {
        this.video.addEventListener("loadedmetadata", () => {
            this.syncCanvasDimensions();
        });
        window.addEventListener("resize", () => {
            if (this.isStreaming) {
                this.syncCanvasDimensions();
            }
        });
    }

    syncCanvasDimensions() {
        if (!this.video.videoWidth) return;
        this.canvas.width = this.video.videoWidth;
        this.canvas.height = this.video.videoHeight;
        this.captureCanvas.width = this.video.videoWidth;
        this.captureCanvas.height = this.video.videoHeight;
    }

    async enumerateCameras(selectElement) {
        if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) {
            console.warn("enumerateDevices not supported in this browser.");
            return;
        }

        try {
            const devices = await navigator.mediaDevices.enumerateDevices();
            const videoDevices = devices.filter(d => d.kind === "videoinput");

            if (selectElement) {
                selectElement.innerHTML = "";
                if (videoDevices.length === 0) {
                    const opt = document.createElement("option");
                    opt.value = "";
                    opt.text = "Default Camera";
                    selectElement.appendChild(opt);
                    return;
                }

                videoDevices.forEach((device, index) => {
                    const opt = document.createElement("option");
                    opt.value = device.deviceId;
                    opt.text = device.label || `Camera ${index + 1}`;
                    selectElement.appendChild(opt);
                });
            }
        } catch (err) {
            console.error("Error enumerating camera devices:", err);
        }
    }

    async startCamera(deviceId = null) {
        if (this.stream) {
            this.stopCamera();
        }

        this.selectedDeviceId = deviceId;
        const constraints = {
            video: {
                width: { ideal: 640 },
                height: { ideal: 480 },
                facingMode: "user"
            },
            audio: false
        };

        if (deviceId) {
            constraints.video.deviceId = { exact: deviceId };
        }

        try {
            this.stream = await navigator.mediaDevices.getUserMedia(constraints);
            this.video.srcObject = this.stream;
            await this.video.play();

            this.isStreaming = true;
            this.video.classList.remove("d-none");
            if (this.placeholder) {
                this.placeholder.classList.add("d-none");
            }
            this.syncCanvasDimensions();
            return { success: true };
        } catch (err) {
            console.error("Camera access error:", err);
            let msg = "Could not access webcam.";
            if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
                msg = "Camera permission was denied. Please allow camera access in your browser settings.";
            } else if (err.name === "NotFoundError" || err.name === "DevicesNotFoundError") {
                msg = "No webcam device was found on this computer.";
            } else if (err.name === "NotReadableError" || err.name === "TrackStartError") {
                msg = "Webcam is already in use by another application.";
            }
            return { success: false, error: msg };
        }
    }

    start(deviceId = null) {
        return this.startCamera(deviceId);
    }

    stopCamera() {
        if (this.stream) {
            this.stream.getTracks().forEach(track => track.stop());
            this.stream = null;
        }
        this.video.srcObject = null;
        this.isStreaming = false;
        this.clearCanvas();
        if (this.placeholder) {
            this.placeholder.classList.remove("d-none");
        }
    }

    stop() {
        return this.stopCamera();
    }

    toggleMirror() {
        this.isMirrored = !this.isMirrored;
        if (this.isMirrored) {
            this.video.classList.remove("unmirrored");
            this.canvas.classList.remove("unmirrored");
        } else {
            this.video.classList.add("unmirrored");
            this.canvas.classList.add("unmirrored");
        }
        return this.isMirrored;
    }

    flipCamera() {
        return this.toggleMirror();
    }

    clearCanvas() {
        this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    }

    captureFrameDataUri(quality = 0.85) {
        if (!this.isStreaming || !this.video.videoWidth) {
            return null;
        }

        const w = this.video.videoWidth;
        const h = this.video.videoHeight;
        this.captureCanvas.width = w;
        this.captureCanvas.height = h;

        this.captureCtx.drawImage(this.video, 0, 0, w, h);
        return this.captureCanvas.toDataURL("image/jpeg", quality);
    }

    captureBase64Frame(quality = 0.85) {
        return this.captureFrameDataUri(quality);
    }

    drawLandmarks(landmarks) {
        this.clearCanvas();
        if (!landmarks || landmarks.length !== 21) {
            return;
        }

        const w = this.canvas.width;
        const h = this.canvas.height;
        const pts = landmarks.map(p => ({
            x: p.x * w,
            y: p.y * h
        }));

        // Draw Skeleton Lines (cyan / sky-blue)
        this.ctx.lineWidth = 3;
        this.ctx.strokeStyle = "#00d2ff";
        this.ctx.lineCap = "round";
        this.ctx.lineJoin = "round";

        for (const [startIdx, endIdx] of this.handConnections) {
            if (pts[startIdx] && pts[endIdx]) {
                this.ctx.beginPath();
                this.ctx.moveTo(pts[startIdx].x, pts[startIdx].y);
                this.ctx.lineTo(pts[endIdx].x, pts[endIdx].y);
                this.ctx.stroke();
            }
        }

        // Draw Joint Nodes
        pts.forEach((pt, idx) => {
            const isFingertipOrWrist = [0, 4, 8, 12, 16, 20].includes(idx);
            const radius = isFingertipOrWrist ? 6 : 4;
            const fillColor = isFingertipOrWrist ? "#ff9900" : "#ffffff";

            // Dark border ring
            this.ctx.beginPath();
            this.ctx.arc(pt.x, pt.y, radius + 1.5, 0, 2 * Math.PI);
            this.ctx.fillStyle = "#0f172a";
            this.ctx.fill();

            // Inner glowing dot
            this.ctx.beginPath();
            this.ctx.arc(pt.x, pt.y, radius, 0, 2 * Math.PI);
            this.ctx.fillStyle = fillColor;
            this.ctx.fill();
        });
    }
}
