/**
 * Text-to-Speech (TTS) Voice Synthesis Engine
 * Uses the native Web Speech API (window.speechSynthesis)
 * with support for voice selection, speed, pitch, and playback controls.
 */

class SpeechEngine {
    constructor() {
        this.synth = window.speechSynthesis || null;
        this.voices = [];
        this.selectedVoice = null;
        this.isSpeaking = false;
        this.isPaused = false;

        this.rate = 1.0;
        this.pitch = 1.0;
        this.volume = 1.0;

        this.onStartCallback = null;
        this.onEndCallback = null;

        this.initVoices();
    }

    get isSupported() {
        return Boolean(this.synth && window.SpeechSynthesisUtterance);
    }

    initVoices(callback = null) {
        if (!this.isSupported) {
            console.warn("Web Speech API is not supported in this browser.");
            return;
        }

        const populate = () => {
            this.voices = this.synth.getVoices();
            if (this.voices.length > 0 && !this.selectedVoice) {
                // Prefer English voices by default
                const enVoice = this.voices.find(v => v.lang.startsWith("en-") || v.lang.startsWith("en_"));
                this.selectedVoice = enVoice || this.voices[0];
            }
            if (callback) callback(this.voices);
        };

        populate();
        if (this.synth.onvoiceschanged !== undefined) {
            this.synth.onvoiceschanged = populate;
        }
    }

    populateVoiceSelect(selectElement) {
        if (!selectElement) return;

        const updateOptions = (voices) => {
            selectElement.innerHTML = "";
            if (!voices || voices.length === 0) {
                const opt = document.createElement("option");
                opt.value = "";
                opt.text = "Default System Voice";
                selectElement.appendChild(opt);
                return;
            }

            voices.forEach((voice, index) => {
                const opt = document.createElement("option");
                opt.value = index;
                opt.text = `${voice.name} (${voice.lang})`;
                if (this.selectedVoice && voice.name === this.selectedVoice.name) {
                    opt.selected = true;
                }
                selectElement.appendChild(opt);
            });
        };

        if (this.voices.length > 0) {
            updateOptions(this.voices);
        } else {
            this.initVoices(updateOptions);
        }

        selectElement.addEventListener("change", (e) => {
            const idx = parseInt(e.target.value);
            if (!isNaN(idx) && this.voices[idx]) {
                this.selectedVoice = this.voices[idx];
            }
        });
    }

    speak(text) {
        if (!this.isSupported) {
            alert("Speech Synthesis is not supported in your browser.");
            return;
        }

        const cleanText = (text || "").trim();
        if (!cleanText) return;

        // Cancel existing speech
        this.stop();

        const utterance = new SpeechSynthesisUtterance(cleanText);
        if (this.selectedVoice) {
            utterance.voice = this.selectedVoice;
        }
        utterance.rate = this.rate;
        utterance.pitch = this.pitch;
        utterance.volume = this.volume;

        utterance.onstart = () => {
            this.isSpeaking = true;
            this.isPaused = false;
            if (this.onStartCallback) this.onStartCallback();
        };

        utterance.onend = () => {
            this.isSpeaking = false;
            this.isPaused = false;
            if (this.onEndCallback) this.onEndCallback();
        };

        utterance.onerror = (e) => {
            console.error("SpeechSynthesis error:", e);
            this.isSpeaking = false;
            this.isPaused = false;
            if (this.onEndCallback) this.onEndCallback();
        };

        this.synth.speak(utterance);
    }

    pause() {
        if (this.isSupported && this.synth.speaking && !this.synth.paused) {
            this.synth.pause();
            this.isPaused = true;
        }
    }

    resume() {
        if (this.isSupported && this.synth.paused) {
            this.synth.resume();
            this.isPaused = false;
        }
    }

    stop() {
        if (this.isSupported) {
            this.synth.cancel();
            this.isSpeaking = false;
            this.isPaused = false;
            if (this.onEndCallback) this.onEndCallback();
        }
    }
}
