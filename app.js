class FFT {
    static compute(real, imag) {
        const n = real.length;
        const bits = Math.log2(n);
        
        if (!Number.isInteger(bits)) {
            throw new Error('FFT size must be power of 2');
        }
        
        const realOut = new Float32Array(n);
        const imagOut = new Float32Array(n);
        
        for (let i = 0; i < n; i++) {
            const j = this.bitReverse(i, bits);
            realOut[j] = real[i];
            imagOut[j] = imag[i];
        }
        
        for (let size = 2; size <= n; size *= 2) {
            const halfSize = size / 2;
            const angleStep = -2 * Math.PI / size;
            
            for (let i = 0; i < n; i += size) {
                for (let j = 0; j < halfSize; j++) {
                    const angle = angleStep * j;
                    const cos = Math.cos(angle);
                    const sin = Math.sin(angle);
                    
                    const tReal = cos * realOut[i + j + halfSize] - sin * imagOut[i + j + halfSize];
                    const tImag = sin * realOut[i + j + halfSize] + cos * imagOut[i + j + halfSize];
                    
                    realOut[i + j + halfSize] = realOut[i + j] - tReal;
                    imagOut[i + j + halfSize] = imagOut[i + j] - tImag;
                    realOut[i + j] += tReal;
                    imagOut[i + j] += tImag;
                }
            }
        }
        
        return { real: realOut, imag: imagOut };
    }
    
    static inverse(real, imag) {
        const n = real.length;
        const conjImag = imag.map(v => -v);
        
        const result = this.compute(real, conjImag);
        
        return {
            real: result.real.map(v => v / n),
            imag: result.imag.map(v => -v / n)
        };
    }
    
    static bitReverse(n, bits) {
        let reversed = 0;
        for (let i = 0; i < bits; i++) {
            reversed = (reversed << 1) | (n & 1);
            n >>= 1;
        }
        return reversed;
    }
}

class SpreadSpectrumWatermark {
    static generatePnSequence(seed, length) {
        const sequence = new Float32Array(length);
        let state = seed >>> 0;
        for (let i = 0; i < length; i++) {
            state = (state * 1664525 + 1013904223) >>> 0;
            sequence[i] = (state & 1) ? 1 : -1;
        }
        return sequence;
    }
    
    static stringToBinary(str) {
        const encoder = new TextEncoder();
        const bytes = encoder.encode(str);
        let binary = '';
        for (let i = 0; i < bytes.length; i++) {
            binary += bytes[i].toString(2).padStart(8, '0');
        }
        return binary;
    }
    
    static binaryToString(binary) {
        const bytes = [];
        for (let i = 0; i < binary.length; i += 8) {
            const byte = binary.substr(i, 8);
            if (byte.length === 8) {
                bytes.push(parseInt(byte, 2));
            }
        }
        const decoder = new TextDecoder();
        try {
            return decoder.decode(new Uint8Array(bytes));
        } catch (e) {
            return '';
        }
    }
    
    static embed(audioBuffer, message, strength = 0.3, spreadFactor = 16) {
        const sampleRate = audioBuffer.sampleRate;
        const numChannels = audioBuffer.numberOfChannels;
        const length = audioBuffer.length;
        
        const fftSize = 2048;
        const hopSize = 1024;
        const freqBins = fftSize / 2;
        
        const startBin = Math.floor(freqBins * 0.15);
        const endBin = Math.floor(freqBins * 0.7);
        const bandWidth = endBin - startBin;
        
        const binaryData = this.stringToBinary(message);
        const messageBits = binaryData.length;
        const pnSeqs = [];
        
        for (let i = 0; i < messageBits; i++) {
            pnSeqs.push(this.generatePnSequence(i + 12345, spreadFactor));
        }
        
        const outputBuffer = new AudioBuffer({
            length: length,
            numberOfChannels: numChannels,
            sampleRate: sampleRate
        });
        
        for (let ch = 0; ch < numChannels; ch++) {
            const inputData = audioBuffer.getChannelData(ch);
            const outputData = outputBuffer.getChannelData(ch);
            
            const numFrames = Math.floor((length - fftSize) / hopSize) + 1;
            const bitsPerFrame = Math.floor(bandWidth / spreadFactor);
            
            const window = new Float32Array(fftSize);
            for (let i = 0; i < fftSize; i++) {
                window[i] = 0.5 * (1 - Math.cos(2 * Math.PI * i / (fftSize - 1)));
            }
            
            const stftReal = [];
            const stftImag = [];
            
            for (let frame = 0; frame < numFrames; frame++) {
                const startSample = frame * hopSize;
                const frameReal = new Float32Array(fftSize);
                const frameImag = new Float32Array(fftSize);
                
                for (let i = 0; i < fftSize; i++) {
                    if (startSample + i < length) {
                        frameReal[i] = inputData[startSample + i] * window[i];
                    }
                }
                
                const fftResult = FFT.compute(frameReal, frameImag);
                stftReal.push(new Float32Array(fftResult.real));
                stftImag.push(new Float32Array(fftResult.imag));
            }
            
            let bitIndex = 0;
            
            for (let frame = 0; frame < numFrames; frame++) {
                for (let b = 0; b < bitsPerFrame && bitIndex < messageBits; b++) {
                    const bit = binaryData[bitIndex] === '1' ? 1 : -1;
                    const baseBin = startBin + b * spreadFactor;
                    const pnSeq = pnSeqs[bitIndex];
                    
                    for (let s = 0; s < spreadFactor; s++) {
                        const binIdx = baseBin + s;
                        if (binIdx < endBin) {
                            const real = stftReal[frame][binIdx];
                            const imag = stftImag[frame][binIdx];
                            const magnitude = Math.sqrt(real * real + imag * imag);
                            
                            if (magnitude > 0.0001) {
                                const delta = magnitude * strength * 0.3 * bit * pnSeq[s];
                                const newMag = magnitude + delta;
                                
                                const phase = Math.atan2(imag, real);
                                stftReal[frame][binIdx] = newMag * Math.cos(phase);
                                stftImag[frame][binIdx] = newMag * Math.sin(phase);
                                
                                const mirrorIdx = fftSize - binIdx;
                                if (mirrorIdx < fftSize && mirrorIdx > 0) {
                                    stftReal[frame][mirrorIdx] = stftReal[frame][binIdx];
                                    stftImag[frame][mirrorIdx] = -stftImag[frame][binIdx];
                                }
                            }
                        }
                    }
                    bitIndex++;
                }
            }
            
            const reconstructed = new Float32Array(length);
            const windowSum = new Float32Array(length);
            
            for (let frame = 0; frame < numFrames; frame++) {
                const startSample = frame * hopSize;
                const ifftResult = FFT.inverse(stftReal[frame], stftImag[frame]);
                
                for (let i = 0; i < fftSize && startSample + i < length; i++) {
                    const sample = ifftResult.real[i] * window[i];
                    reconstructed[startSample + i] += sample;
                    windowSum[startSample + i] += window[i] * window[i];
                }
            }
            
            for (let i = 0; i < length; i++) {
                if (windowSum[i] > 0) {
                    outputData[i] = reconstructed[i] / windowSum[i] * 2;
                }
            }
            
            let maxVal = 0;
            for (let i = 0; i < length; i++) {
                const absVal = Math.abs(outputData[i]);
                if (absVal > maxVal) maxVal = absVal;
            }
            if (maxVal > 1) {
                for (let i = 0; i < length; i++) {
                    outputData[i] /= maxVal;
                }
            }
        }
        
        return outputBuffer;
    }
    
    static detect(audioBuffer, spreadFactor = 16) {
        const numChannels = audioBuffer.numberOfChannels;
        const length = audioBuffer.length;
        
        const fftSize = 2048;
        const hopSize = 1024;
        const freqBins = fftSize / 2;
        
        const startBin = Math.floor(freqBins * 0.15);
        const endBin = Math.floor(freqBins * 0.7);
        const bandWidth = endBin - startBin;
        
        const channelData = audioBuffer.getChannelData(0);
        const numFrames = Math.floor((length - fftSize) / hopSize) + 1;
        const bitsPerFrame = Math.floor(bandWidth / spreadFactor);
        
        const window = new Float32Array(fftSize);
        for (let i = 0; i < fftSize; i++) {
            window[i] = 0.5 * (1 - Math.cos(2 * Math.PI * i / (fftSize - 1)));
        }
        
        const magnitudes = [];
        
        for (let frame = 0; frame < numFrames; frame++) {
            const startSample = frame * hopSize;
            const frameReal = new Float32Array(fftSize);
            const frameImag = new Float32Array(fftSize);
            
            for (let i = 0; i < fftSize; i++) {
                if (startSample + i < length) {
                    frameReal[i] = channelData[startSample + i] * window[i];
                }
            }
            
            const fftResult = FFT.compute(frameReal, frameImag);
            const mag = new Float32Array(freqBins);
            for (let i = 0; i < freqBins; i++) {
                mag[i] = Math.sqrt(fftResult.real[i] ** 2 + fftResult.imag[i] ** 2);
            }
            magnitudes.push(mag);
        }
        
        const detectedBits = [];
        const correlations = [];
        
        const maxBits = Math.min(bitsPerFrame * 5, 400);
        
        for (let b = 0; b < maxBits; b++) {
            let correlation = 0;
            let energy = 0;
            const pnSeq = this.generatePnSequence(b + 12345, spreadFactor);
            
            for (let frame = 0; frame < numFrames; frame++) {
                const baseBin = startBin + (b % bitsPerFrame) * spreadFactor;
                
                let frameCorr = 0;
                let frameEnergy = 0;
                
                for (let s = 0; s < spreadFactor; s++) {
                    const binIdx = baseBin + s;
                    if (binIdx < endBin) {
                        const mag = magnitudes[frame][binIdx];
                        frameCorr += mag * pnSeq[s];
                        frameEnergy += mag * mag;
                    }
                }
                
                correlation += frameCorr;
                energy += frameEnergy;
            }
            
            correlations.push(correlation);
            
            const normalizedCorr = energy > 0 ? correlation / Math.sqrt(energy) : 0;
            detectedBits.push(normalizedCorr > 0 ? '1' : '0');
        }
        
        let bestText = '';
        let bestScore = -1;
        
        for (let offset = 0; offset < 8; offset++) {
            const binary = detectedBits.slice(offset).join('');
            const text = this.binaryToString(binary);
            const printable = text.replace(/[^\x20-\x7E]/g, '');
            
            let score = 0;
            for (let i = 0; i < printable.length; i++) {
                const code = printable.charCodeAt(i);
                if ((code >= 48 && code <= 57) || (code >= 65 && code <= 90) || 
                    (code >= 97 && code <= 122) || code === 95 || code === 45) {
                    score += 2;
                } else {
                    score += 0.5;
                }
            }
            
            if (score > bestScore && printable.length > 0) {
                bestScore = score;
                bestText = printable;
            }
        }
        
        return {
            message: bestText,
            bitsDetected: detectedBits.length,
            correlations: correlations.slice(0, 10)
        };
    }
}

class RealtimeWatermarkProcessor {
    constructor(sampleRate) {
        this.sampleRate = sampleRate;
        this.fftSize = 2048;
        this.hopSize = 512;
        this.freqBins = this.fftSize / 2;
        this.startBin = Math.floor(this.freqBins * 0.15);
        this.endBin = Math.floor(this.freqBins * 0.7);
        this.bandWidth = this.endBin - this.startBin;
        
        this.watermarkEnabled = false;
        this.message = '';
        this.strength = 0.3;
        this.spreadFactor = 16;
        
        this.binaryData = '';
        this.pnSeqs = [];
        this.messageBits = 0;
        this.bitsPerFrame = 0;
        this.bitIndex = 0;
        this.frameCount = 0;
        
        this.inputBuffer = null;
        this.outputBuffer = null;
        this.windowBuffer = null;
        this.numChannels = 2;
        
        this.initialized = false;
    }
    
    setWatermark(enabled, message, strength, spreadFactor) {
        this.watermarkEnabled = enabled;
        this.message = message;
        this.strength = strength;
        this.spreadFactor = spreadFactor;
        
        if (enabled && message) {
            this.binaryData = this.stringToBinary(message);
            this.messageBits = this.binaryData.length;
            this.bitsPerFrame = Math.floor(this.bandWidth / spreadFactor);
            
            this.pnSeqs = [];
            for (let i = 0; i < this.messageBits; i++) {
                this.pnSeqs.push(this.generatePnSequence(i + 12345, spreadFactor));
            }
            this.bitIndex = 0;
        }
    }
    
    stringToBinary(str) {
        const encoder = new TextEncoder();
        const bytes = encoder.encode(str);
        let binary = '';
        for (let i = 0; i < bytes.length; i++) {
            binary += bytes[i].toString(2).padStart(8, '0');
        }
        return binary;
    }
    
    generatePnSequence(seed, length) {
        const sequence = new Float32Array(length);
        let state = seed >>> 0;
        for (let i = 0; i < length; i++) {
            state = (state * 1664525 + 1013904223) >>> 0;
            sequence[i] = (state & 1) ? 1 : -1;
        }
        return sequence;
    }
    
    hannWindow(n, size) {
        return 0.5 * (1 - Math.cos(2 * Math.PI * n / (size - 1)));
    }
    
    init(numChannels) {
        this.numChannels = numChannels;
        
        this.inputRingBuffers = [];
        this.outputRingBuffers = [];
        this.windowSums = [];
        
        for (let ch = 0; ch < numChannels; ch++) {
            this.inputRingBuffers.push(new Float32Array(this.fftSize * 2));
            this.outputRingBuffers.push(new Float32Array(this.fftSize * 4));
            this.windowSums.push(new Float32Array(this.fftSize * 4));
        }
        
        this.windowCoeffs = new Float32Array(this.fftSize);
        for (let i = 0; i < this.fftSize; i++) {
            this.windowCoeffs[i] = this.hannWindow(i, this.fftSize);
        }
        
        this.inputWritePos = 0;
        this.outputReadPos = 0;
        this.framesProcessed = 0;
        this.samplesSinceLastFrame = 0;
        this.initialized = true;
    }
    
    process(inputChannels, outputChannels) {
        const numChannels = inputChannels.length;
        const frameSize = inputChannels[0].length;
        
        if (!this.initialized || this.numChannels !== numChannels) {
            this.init(numChannels);
        }
        
        for (let ch = 0; ch < numChannels; ch++) {
            const input = inputChannels[ch];
            const output = outputChannels[ch];
            const inRing = this.inputRingBuffers[ch];
            const outRing = this.outputRingBuffers[ch];
            const winSum = this.windowSums[ch];
            const ringMask = outRing.length - 1;
            
            for (let i = 0; i < frameSize; i++) {
                inRing[this.inputWritePos % inRing.length] = input[i];
                
                if (this.watermarkEnabled && this.messageBits > 0) {
                    this.samplesSinceLastFrame++;
                    
                    if (this.samplesSinceLastFrame >= this.hopSize && this.inputWritePos >= this.fftSize - 1) {
                        this.samplesSinceLastFrame = 0;
                        
                        const frameReal = new Float32Array(this.fftSize);
                        const frameImag = new Float32Array(this.fftSize);
                        
                        const startRead = (this.inputWritePos - this.fftSize + 1 + inRing.length) % inRing.length;
                        
                        for (let j = 0; j < this.fftSize; j++) {
                            const idx = (startRead + j) % inRing.length;
                            frameReal[j] = inRing[idx] * this.windowCoeffs[j];
                        }
                        
                        this.processFrame(frameReal, frameImag);
                        
                        const ifftResult = FFT.inverse(frameReal, frameImag);
                        
                        const writeStart = this.outputReadPos;
                        for (let j = 0; j < this.fftSize; j++) {
                            const idx = (writeStart + j) & ringMask;
                            const weightedSample = ifftResult.real[j] * this.windowCoeffs[j];
                            outRing[idx] += weightedSample;
                            winSum[idx] += this.windowCoeffs[j] * this.windowCoeffs[j];
                        }
                        
                        this.framesProcessed++;
                    }
                    
                    const outIdx = this.outputReadPos & ringMask;
                    const ws = winSum[outIdx];
                    
                    if (ws > 0.001) {
                        const processed = outRing[outIdx] / ws;
                        output[i] = input[i] * 0.5 + processed * 0.5;
                    } else {
                        output[i] = input[i];
                    }
                    
                    outRing[outIdx] = 0;
                    winSum[outIdx] = 0;
                    
                } else {
                    output[i] = input[i];
                }
                
                this.inputWritePos++;
                this.outputReadPos++;
            }
        }
    }
    
    processFrame(real, imag) {
        if (!this.watermarkEnabled || this.messageBits === 0) return;
        
        const fftResult = FFT.compute(real, imag);
        
        for (let b = 0; b < this.bitsPerFrame; b++) {
            const bitIdx = this.bitIndex % this.messageBits;
            const bit = this.binaryData[bitIdx] === '1' ? 1 : -1;
            const baseBin = this.startBin + b * this.spreadFactor;
            const pnSeq = this.pnSeqs[bitIdx];
            
            for (let s = 0; s < this.spreadFactor; s++) {
                const binIdx = baseBin + s;
                if (binIdx < this.endBin) {
                    const r = fftResult.real[binIdx];
                    const im = fftResult.imag[binIdx];
                    const magnitude = Math.sqrt(r * r + im * im);
                    
                    if (magnitude > 0.0001) {
                        const delta = magnitude * this.strength * 0.3 * bit * pnSeq[s];
                        const newMag = magnitude + delta;
                        
                        const phase = Math.atan2(im, r);
                        fftResult.real[binIdx] = newMag * Math.cos(phase);
                        fftResult.imag[binIdx] = newMag * Math.sin(phase);
                        
                        const mirrorIdx = this.fftSize - binIdx;
                        if (mirrorIdx < this.fftSize && mirrorIdx > 0) {
                            fftResult.real[mirrorIdx] = fftResult.real[binIdx];
                            fftResult.imag[mirrorIdx] = -fftResult.imag[binIdx];
                        }
                    }
                }
            }
            this.bitIndex++;
        }
        
        for (let i = 0; i < this.fftSize; i++) {
            real[i] = fftResult.real[i];
            imag[i] = fftResult.imag[i];
        }
        
        this.frameCount++;
    }
}

class RealtimeWatermarkNode {
    constructor(audioContext, numChannels = 2) {
        this.context = audioContext;
        this.processor = audioContext.createScriptProcessor(4096, numChannels, numChannels);
        this.watermarkProcessor = new RealtimeWatermarkProcessor(audioContext.sampleRate);
        
        this.processor.onaudioprocess = (e) => {
            const inputChannels = [];
            const outputChannels = [];
            
            for (let ch = 0; ch < e.inputBuffer.numberOfChannels; ch++) {
                inputChannels.push(e.inputBuffer.getChannelData(ch));
                outputChannels.push(e.outputBuffer.getChannelData(ch));
            }
            
            this.watermarkProcessor.process(inputChannels, outputChannels);
        };
        
        this.input = this.processor;
        this.output = this.processor;
    }
    
    setWatermark(enabled, message, strength, spreadFactor) {
        this.watermarkProcessor.setWatermark(enabled, message, strength, spreadFactor);
    }
    
    connect(node) {
        this.output.connect(node);
    }
    
    disconnect() {
        this.output.disconnect();
    }
}

class AudioVisualizer {
    constructor() {
        this.audioContext = null;
        this.analyser = null;
        this.gainNode = null;
        this.source = null;
        this.audioBuffer = null;
        this.isPlaying = false;
        this.startTime = 0;
        this.pauseTime = 0;
        this.animationId = null;
        this.fadeAnimationId = null;
        
        this.watermarkNode = null;
        this.realtimeWatermarkEnabled = false;
        
        this.mediaRecorder = null;
        this.recordedChunks = [];
        this.isRecording = false;
        this.mediaStreamDest = null;
        this.recordStartTime = 0;
        this.recordTimerId = null;
        
        this.barCount = 128;
        this.showWaveform = true;
        this.rotation = 0;
        
        this.lastFreqData = null;
        this.lastTimeData = null;
        this.fadeAlpha = 1;
        this.isFading = false;
        
        this.initElements();
        this.initCanvas();
        this.bindEvents();
        this.updateStatus('请选择一个音频文件开始');
    }

    initElements() {
        this.audio = document.getElementById('audio');
        this.audioFileInput = document.getElementById('audioFile');
        this.fileName = document.getElementById('fileName');
        this.playBtn = document.getElementById('playBtn');
        this.playIcon = document.getElementById('playIcon');
        this.stopBtn = document.getElementById('stopBtn');
        this.volumeSlider = document.getElementById('volume');
        this.volumeValue = document.getElementById('volumeValue');
        this.progress = document.getElementById('progress');
        this.currentTimeEl = document.getElementById('currentTime');
        this.durationEl = document.getElementById('duration');
        this.progressBar = document.querySelector('.progress-bar');
        
        this.canvas3d = document.getElementById('canvas3d');
        this.ctx3d = this.canvas3d.getContext('2d');
        this.waveformCanvas = document.getElementById('waveformCanvas');
        this.waveformCtx = this.waveformCanvas.getContext('2d');
        
        this.userIdInput = document.getElementById('userId');
        this.watermarkStrength = document.getElementById('watermarkStrength');
        this.strengthValue = document.getElementById('strengthValue');
        this.spreadFactor = document.getElementById('spreadFactor');
        this.spreadValue = document.getElementById('spreadValue');
        this.embedBtn = document.getElementById('embedBtn');
        this.detectBtn = document.getElementById('detectBtn');
        
        this.realtimeWatermarkCheckbox = document.getElementById('realtimeWatermark');
        this.realtimeControls = document.getElementById('realtimeControls');
        this.recordBtn = document.getElementById('recordBtn');
        this.stopRecordBtn = document.getElementById('stopRecordBtn');
        this.recordIndicator = document.getElementById('recordIndicator');
        this.recordStatus = document.getElementById('recordStatus');
        this.recordTimeEl = document.getElementById('recordTime');
        
        this.barCountInput = document.getElementById('barCount');
        this.barCountValue = document.getElementById('barCountValue');
        this.showWaveformCheckbox = document.getElementById('showWaveform');
        
        this.statusText = document.getElementById('statusText');
        this.modal = document.getElementById('resultModal');
        this.modalTitle = document.getElementById('modalTitle');
        this.modalMessage = document.getElementById('modalMessage');
        this.closeModal = document.getElementById('closeModal');
    }

    initCanvas() {
        this.resizeCanvas();
        window.addEventListener('resize', () => this.resizeCanvas());
    }

    resizeCanvas() {
        const dpr = window.devicePixelRatio || 1;
        
        const container3d = this.canvas3d.parentElement;
        this.canvas3d.width = container3d.clientWidth * dpr;
        this.canvas3d.height = container3d.clientHeight * dpr;
        this.ctx3d.scale(dpr, dpr);
        this.canvas3d.style.width = container3d.clientWidth + 'px';
        this.canvas3d.style.height = container3d.clientHeight + 'px';
        
        const containerWave = this.waveformCanvas.parentElement;
        this.waveformCanvas.width = containerWave.clientWidth * dpr;
        this.waveformCanvas.height = containerWave.clientHeight * dpr;
        this.waveformCtx.scale(dpr, dpr);
        this.waveformCanvas.style.width = containerWave.clientWidth + 'px';
        this.waveformCanvas.style.height = containerWave.clientHeight + 'px';
    }

    bindEvents() {
        this.audioFileInput.addEventListener('change', (e) => this.handleFileSelect(e));
        this.playBtn.addEventListener('click', () => this.togglePlay());
        this.stopBtn.addEventListener('click', () => this.stop());
        this.volumeSlider.addEventListener('input', () => this.setVolume());
        this.progressBar.addEventListener('click', (e) => this.seek(e));
        
        this.watermarkStrength.addEventListener('input', () => {
            this.strengthValue.textContent = this.watermarkStrength.value + '%';
            this.updateRealtimeWatermark();
        });
        this.spreadFactor.addEventListener('input', () => {
            this.spreadValue.textContent = this.spreadFactor.value;
            this.updateRealtimeWatermark();
        });
        this.userIdInput.addEventListener('input', () => {
            this.updateRealtimeWatermark();
        });
        
        this.realtimeWatermarkCheckbox.addEventListener('change', () => {
            this.realtimeWatermarkEnabled = this.realtimeWatermarkCheckbox.checked;
            if (this.realtimeWatermarkEnabled) {
                this.realtimeControls.style.display = 'flex';
                if (this.audioBuffer) {
                    this.recordBtn.disabled = false;
                }
            } else {
                this.realtimeControls.style.display = 'none';
                this.stopRecording();
            }
            this.updateRealtimeWatermark();
        });
        
        this.recordBtn.addEventListener('click', () => this.startRecording());
        this.stopRecordBtn.addEventListener('click', () => this.stopRecording());
        
        this.barCountInput.addEventListener('input', () => {
            this.barCount = parseInt(this.barCountInput.value);
            this.barCountValue.textContent = this.barCount;
        });
        this.showWaveformCheckbox.addEventListener('change', () => {
            this.showWaveform = this.showWaveformCheckbox.checked;
        });
        
        this.embedBtn.addEventListener('click', () => this.embedWatermark());
        this.detectBtn.addEventListener('click', () => this.detectWatermark());
        this.closeModal.addEventListener('click', () => this.modal.classList.remove('show'));
        
        this.modal.addEventListener('click', (e) => {
            if (e.target === this.modal) this.modal.classList.remove('show');
        });
        
        document.querySelectorAll('.tab-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                const tab = btn.dataset.tab;
                document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
                document.querySelectorAll('.visualization-tab').forEach(t => t.classList.remove('active'));
                btn.classList.add('active');
                document.getElementById(tab).classList.add('active');
                this.resizeCanvas();
            });
        });
        
        this.setVolume();
    }

    updateRealtimeWatermark() {
        if (!this.watermarkNode) return;
        const strength = parseInt(this.watermarkStrength.value) / 100;
        const spreadFactor = parseInt(this.spreadFactor.value);
        const userId = this.userIdInput.value.trim();
        this.watermarkNode.setWatermark(
            this.realtimeWatermarkEnabled && userId.length > 0,
            userId,
            strength,
            spreadFactor
        );
    }

    handleFileSelect(e) {
        const file = e.target.files[0];
        if (!file) return;
        
        this.fileName.textContent = file.name;
        this.updateStatus('正在加载音频文件...');
        
        if (this.isRecording) {
            this.stopRecording();
        }
        this.stop();
        
        if (this.audioContext) {
            this.audioContext.close();
        }
        this.audioContext = new (window.AudioContext || window.webkitAudioContext)();
        
        const numChannels = 2;
        this.watermarkNode = new RealtimeWatermarkNode(this.audioContext, numChannels);
        
        this.analyser = this.audioContext.createAnalyser();
        this.analyser.fftSize = 2048;
        this.gainNode = this.audioContext.createGain();
        
        this.mediaStreamDest = this.audioContext.createMediaStreamDestination();
        
        this.watermarkNode.connect(this.gainNode);
        this.gainNode.connect(this.analyser);
        this.analyser.connect(this.audioContext.destination);
        this.analyser.connect(this.mediaStreamDest);
        
        this.updateRealtimeWatermark();
        
        const reader = new FileReader();
        reader.onload = (ev) => {
            this.audioContext.decodeAudioData(ev.target.result, (buffer) => {
                this.audioBuffer = buffer;
                this.durationEl.textContent = this.formatTime(buffer.duration);
                this.playBtn.disabled = false;
                this.stopBtn.disabled = false;
                this.embedBtn.disabled = false;
                this.detectBtn.disabled = false;
                
                if (this.realtimeWatermarkEnabled) {
                    this.recordBtn.disabled = false;
                }
                
                this.updateStatus('音频加载完成，点击播放开始');
                this.setVolume();
            }, (error) => {
                this.updateStatus('音频解码失败: ' + error.message);
                this.showModal('错误', '音频解码失败: ' + error.message);
            });
        };
        reader.readAsArrayBuffer(file);
    }

    togglePlay() {
        if (!this.audioContext || !this.audioBuffer) return;
        
        if (this.isPlaying) {
            this.pause();
        } else {
            this.play();
        }
    }

    play() {
        if (!this.audioContext || !this.audioBuffer) return;
        
        if (this.audioContext.state === 'suspended') {
            this.audioContext.resume();
        }
        
        this.source = this.audioContext.createBufferSource();
        this.source.buffer = this.audioBuffer;
        if (this.watermarkNode) {
            this.source.connect(this.watermarkNode.input);
        } else {
            this.source.connect(this.gainNode);
        }
        
        const offset = this.pauseTime;
        this.source.start(0, offset);
        this.startTime = this.audioContext.currentTime - offset;
        
        this.isPlaying = true;
        this.playIcon.textContent = '⏸';
        
        if (this.fadeAnimationId) {
            cancelAnimationFrame(this.fadeAnimationId);
            this.fadeAnimationId = null;
            this.isFading = false;
        }
        this.fadeAlpha = 1;
        
        this.source.onended = () => {
            if (this.isPlaying && this.audioContext.currentTime - this.startTime >= this.audioBuffer.duration) {
                if (this.isRecording) {
                    this.stopRecording();
                }
                this.stop();
            }
        };
        
        this.animate();
    }

    pause() {
        if (!this.source) return;
        
        this.pauseTime = this.audioContext.currentTime - this.startTime;
        this.source.stop();
        this.isPlaying = false;
        this.playIcon.textContent = '▶';
        
        if (this.animationId) {
            cancelAnimationFrame(this.animationId);
            this.animationId = null;
        }
        
        if (this.lastFreqData || this.lastTimeData) {
            this.startFadeOut(false);
        }
    }

    stop() {
        if (this.source) {
            try {
                this.source.stop();
            } catch (e) {}
        }
        
        this.isPlaying = false;
        this.playIcon.textContent = '▶';
        this.pauseTime = 0;
        this.progress.style.width = '0%';
        this.currentTimeEl.textContent = '0:00';
        
        if (this.animationId) {
            cancelAnimationFrame(this.animationId);
            this.animationId = null;
        }
        
        if (this.lastFreqData || this.lastTimeData) {
            this.startFadeOut(true);
        } else {
            this.clearCanvases();
        }
    }

    setVolume() {
        const volume = this.volumeSlider.value / 100;
        this.volumeValue.textContent = this.volumeSlider.value + '%';
        
        if (this.gainNode) {
            this.gainNode.gain.value = volume;
        }
    }

    seek(e) {
        if (!this.audioBuffer) return;
        
        const rect = this.progressBar.getBoundingClientRect();
        const percent = (e.clientX - rect.left) / rect.width;
        const seekTime = percent * this.audioBuffer.duration;
        
        if (this.isPlaying) {
            this.pause();
            this.pauseTime = seekTime;
            this.play();
        } else {
            this.pauseTime = seekTime;
            this.progress.style.width = (percent * 100) + '%';
            this.currentTimeEl.textContent = this.formatTime(seekTime);
        }
    }

    animate() {
        if (!this.isPlaying) return;
        
        this.animationId = requestAnimationFrame(() => this.animate());
        
        const currentTime = this.audioContext.currentTime - this.startTime;
        const progress = (currentTime / this.audioBuffer.duration) * 100;
        this.progress.style.width = Math.min(progress, 100) + '%';
        this.currentTimeEl.textContent = this.formatTime(currentTime);
        
        if (this.analyser) {
            const bufferLength = this.analyser.frequencyBinCount;
            if (!this.lastFreqData || this.lastFreqData.length !== bufferLength) {
                this.lastFreqData = new Uint8Array(bufferLength);
            }
            this.analyser.getByteFrequencyData(this.lastFreqData);
            
            if (!this.lastTimeData || this.lastTimeData.length !== this.analyser.fftSize) {
                this.lastTimeData = new Uint8Array(this.analyser.fftSize);
            }
            this.analyser.getByteTimeDomainData(this.lastTimeData);
        }
        
        this.fadeAlpha = 1;
        this.draw3DSpectrum(this.lastFreqData, this.fadeAlpha);
        this.drawWaveform(this.lastFreqData, this.lastTimeData, this.fadeAlpha);
        
        this.rotation += 0.003;
    }

    startFadeOut(clearAtEnd) {
        if (this.fadeAnimationId) {
            cancelAnimationFrame(this.fadeAnimationId);
        }
        
        this.isFading = true;
        this.fadeAlpha = 1;
        const fadeSpeed = 0.012;
        const minAlpha = clearAtEnd ? 0 : 0.15;
        
        const fadeStep = () => {
            this.fadeAlpha -= fadeSpeed;
            
            if (this.fadeAlpha <= minAlpha) {
                this.fadeAlpha = minAlpha;
                this.isFading = false;
                this.fadeAnimationId = null;
                
                if (clearAtEnd) {
                    this.clearCanvases();
                    this.lastFreqData = null;
                    this.lastTimeData = null;
                } else {
                    this.draw3DSpectrum(this.lastFreqData, this.fadeAlpha);
                    this.drawWaveform(this.lastFreqData, this.lastTimeData, this.fadeAlpha);
                }
                return;
            }
            
            this.draw3DSpectrum(this.lastFreqData, this.fadeAlpha);
            this.drawWaveform(this.lastFreqData, this.lastTimeData, this.fadeAlpha);
            
            this.fadeAnimationId = requestAnimationFrame(fadeStep);
        };
        
        fadeStep();
    }

    clearCanvases() {
        const dpr = window.devicePixelRatio || 1;
        const w3d = this.canvas3d.width / dpr;
        const h3d = this.canvas3d.height / dpr;
        this.ctx3d.clearRect(0, 0, w3d, h3d);
        
        const ww = this.waveformCanvas.width / dpr;
        const wh = this.waveformCanvas.height / dpr;
        this.waveformCtx.clearRect(0, 0, ww, wh);
    }

    draw3DSpectrum(freqData = null, alpha = 1) {
        if (!freqData && !this.analyser) return;
        
        const dpr = window.devicePixelRatio || 1;
        const width = this.canvas3d.width / dpr;
        const height = this.canvas3d.height / dpr;
        
        this.ctx3d.clearRect(0, 0, width, height);
        
        const bgGradient = this.ctx3d.createLinearGradient(0, 0, 0, height);
        bgGradient.addColorStop(0, `rgba(20, 20, 40, ${0.3 * alpha})`);
        bgGradient.addColorStop(1, `rgba(10, 10, 20, ${0.9 * alpha})`);
        this.ctx3d.fillStyle = bgGradient;
        this.ctx3d.fillRect(0, 0, width, height);
        
        let dataArray;
        let bufferLength;
        
        if (freqData) {
            dataArray = freqData;
            bufferLength = freqData.length;
        } else {
            bufferLength = this.analyser.frequencyBinCount;
            dataArray = new Uint8Array(bufferLength);
            this.analyser.getByteFrequencyData(dataArray);
        }
        
        const numBars = this.barCount;
        const step = Math.floor(bufferLength / numBars);
        const bars = [];
        
        for (let i = 0; i < numBars; i++) {
            let sum = 0;
            for (let j = 0; j < step; j++) {
                sum += dataArray[i * step + j];
            }
            bars.push(sum / step / 255);
        }
        
        const centerX = width / 2;
        const centerY = height / 2;
        const radius = Math.min(width, height) * 0.25;
        const barMaxHeight = height * 0.35;
        
        this.ctx3d.save();
        this.ctx3d.translate(centerX, centerY + 60);
        this.ctx3d.globalAlpha = alpha;
        
        this.drawGround(radius, alpha);
        
        for (let i = 0; i < numBars; i++) {
            const angle = (i / numBars) * Math.PI * 2 + this.rotation;
            const value = bars[i];
            const barHeight = value * barMaxHeight + 3;
            
            const hue = (i / numBars) * 360;
            const saturation = 70 + value * 30;
            const lightness = 45 + value * 35;
            
            const innerRadius = radius;
            const outerRadius = radius + barHeight;
            
            const halfWidth = 0.015 + value * 0.01;
            
            const x1 = Math.cos(angle - halfWidth) * innerRadius;
            const y1 = Math.sin(angle - halfWidth) * innerRadius * 0.4;
            const x2 = Math.cos(angle + halfWidth) * innerRadius;
            const y2 = Math.sin(angle + halfWidth) * innerRadius * 0.4;
            const x3 = Math.cos(angle + halfWidth) * outerRadius;
            const y3 = Math.sin(angle + halfWidth) * outerRadius * 0.4;
            const x4 = Math.cos(angle - halfWidth) * outerRadius;
            const y4 = Math.sin(angle - halfWidth) * outerRadius * 0.4;
            
            const topY3 = y3 - barHeight * 0.7;
            const topY4 = y4 - barHeight * 0.7;
            const topY1 = y1 - barHeight * 0.7;
            const topY2 = y2 - barHeight * 0.7;
            
            this.ctx3d.beginPath();
            this.ctx3d.moveTo(x1, y1);
            this.ctx3d.lineTo(x2, y2);
            this.ctx3d.lineTo(x3, y3);
            this.ctx3d.lineTo(x4, y4);
            this.ctx3d.closePath();
            
            const sideGradient = this.ctx3d.createLinearGradient(x1, y1, x3, y3);
            sideGradient.addColorStop(0, `hsla(${hue}, ${saturation}%, ${lightness}%, ${0.85 * alpha})`);
            sideGradient.addColorStop(1, `hsla(${hue + 30}, ${saturation}%, ${lightness - 25}%, ${0.6 * alpha})`);
            this.ctx3d.fillStyle = sideGradient;
            this.ctx3d.fill();
            
            this.ctx3d.beginPath();
            this.ctx3d.moveTo(x4, y4);
            this.ctx3d.lineTo(x3, y3);
            this.ctx3d.lineTo(x3, topY3);
            this.ctx3d.lineTo(x4, topY4);
            this.ctx3d.closePath();
            
            const frontGradient = this.ctx3d.createLinearGradient(0, y4, 0, topY4);
            frontGradient.addColorStop(0, `hsla(${hue}, ${saturation + 10}%, ${lightness + 5}%, ${0.9 * alpha})`);
            frontGradient.addColorStop(1, `hsla(${hue + 20}, ${saturation + 20}%, ${lightness + 25}%, ${alpha})`);
            this.ctx3d.fillStyle = frontGradient;
            this.ctx3d.fill();
            
            this.ctx3d.beginPath();
            this.ctx3d.moveTo(x1, topY1);
            this.ctx3d.lineTo(x2, topY2);
            this.ctx3d.lineTo(x3, topY3);
            this.ctx3d.lineTo(x4, topY4);
            this.ctx3d.closePath();
            this.ctx3d.fillStyle = `hsla(${hue + 20}, ${saturation + 20}%, ${lightness + 35}%, ${0.95 * alpha})`;
            this.ctx3d.fill();
            
            if (value > 0.5) {
                this.ctx3d.shadowColor = `hsla(${hue}, 100%, 70%, ${0.4 * alpha})`;
                this.ctx3d.shadowBlur = 10 * value * alpha;
            }
        }
        
        this.ctx3d.restore();
        
        this.ctx3d.save();
        this.ctx3d.globalAlpha = 0.25 * alpha;
        const centerGlow = this.ctx3d.createRadialGradient(centerX, centerY + 60, 0, centerX, centerY + 60, radius * 1.5);
        centerGlow.addColorStop(0, 'rgba(0, 219, 222, 0.4)');
        centerGlow.addColorStop(0.5, 'rgba(252, 0, 255, 0.2)');
        centerGlow.addColorStop(1, 'rgba(0, 0, 0, 0)');
        this.ctx3d.fillStyle = centerGlow;
        this.ctx3d.beginPath();
        this.ctx3d.arc(centerX, centerY + 60, radius * 1.5, 0, Math.PI * 2);
        this.ctx3d.fill();
        this.ctx3d.restore();
    }

    drawGround(radius, alpha = 1) {
        this.ctx3d.save();
        
        for (let i = 0; i < 6; i++) {
            const r = radius * (0.4 + i * 0.18);
            this.ctx3d.beginPath();
            this.ctx3d.ellipse(0, 0, r, r * 0.4, 0, 0, Math.PI * 2);
            this.ctx3d.strokeStyle = `rgba(0, 219, 222, ${(0.08 + i * 0.04) * alpha})`;
            this.ctx3d.lineWidth = 1;
            this.ctx3d.stroke();
        }
        
        const lines = 24;
        for (let i = 0; i < lines; i++) {
            const angle = (i / lines) * Math.PI * 2 + this.rotation;
            const innerR = radius * 0.4;
            const outerR = radius * 1.3;
            
            this.ctx3d.beginPath();
            this.ctx3d.moveTo(Math.cos(angle) * innerR, Math.sin(angle) * innerR * 0.4);
            this.ctx3d.lineTo(Math.cos(angle) * outerR, Math.sin(angle) * outerR * 0.4);
            this.ctx3d.strokeStyle = `rgba(0, 219, 222, ${0.06 * alpha})`;
            this.ctx3d.stroke();
        }
        
        this.ctx3d.restore();
    }

    drawWaveform(freqData = null, timeData = null, alpha = 1) {
        if (!freqData && !timeData && !this.analyser) return;
        
        const dpr = window.devicePixelRatio || 1;
        const width = this.waveformCanvas.width / dpr;
        const height = this.waveformCanvas.height / dpr;
        
        this.waveformCtx.clearRect(0, 0, width, height);
        
        const bgGradient = this.waveformCtx.createLinearGradient(0, 0, 0, height);
        bgGradient.addColorStop(0, `rgba(20, 20, 40, ${0.3 * alpha})`);
        bgGradient.addColorStop(1, `rgba(10, 10, 20, ${0.9 * alpha})`);
        this.waveformCtx.fillStyle = bgGradient;
        this.waveformCtx.fillRect(0, 0, width, height);
        
        this.waveformCtx.globalAlpha = alpha;
        
        if (this.showWaveform) {
            let waveData;
            
            if (timeData) {
                waveData = timeData;
            } else if (this.analyser) {
                waveData = new Uint8Array(this.analyser.fftSize);
                this.analyser.getByteTimeDomainData(waveData);
            }
            
            if (waveData) {
                this.waveformCtx.lineWidth = 2;
                this.waveformCtx.strokeStyle = `rgba(0, 219, 222, ${0.8 * alpha})`;
                this.waveformCtx.beginPath();
                
                const sliceWidth = width / waveData.length;
                let x = 0;
                
                for (let i = 0; i < waveData.length; i++) {
                    const v = waveData[i] / 128.0;
                    const y = (v * height) / 2;
                    
                    if (i === 0) {
                        this.waveformCtx.moveTo(x, y);
                    } else {
                        this.waveformCtx.lineTo(x, y);
                    }
                    
                    x += sliceWidth;
                }
                
                this.waveformCtx.lineTo(width, height / 2);
                this.waveformCtx.stroke();
                
                this.waveformCtx.lineTo(0, height / 2);
                this.waveformCtx.closePath();
                const waveGradient = this.waveformCtx.createLinearGradient(0, 0, 0, height);
                waveGradient.addColorStop(0, `rgba(0, 219, 222, ${0.3 * alpha})`);
                waveGradient.addColorStop(0.5, `rgba(252, 0, 255, ${0.1 * alpha})`);
                waveGradient.addColorStop(1, `rgba(0, 219, 222, ${0.3 * alpha})`);
                this.waveformCtx.fillStyle = waveGradient;
                this.waveformCtx.fill();
            }
        }
        
        let freqArr;
        let bufferLength;
        
        if (freqData) {
            freqArr = freqData;
            bufferLength = freqData.length;
        } else if (this.analyser) {
            bufferLength = this.analyser.frequencyBinCount;
            freqArr = new Uint8Array(bufferLength);
            this.analyser.getByteFrequencyData(freqArr);
        }
        
        if (freqArr) {
            const numBars = this.barCount;
            const step = Math.floor(bufferLength / numBars);
            const barWidth = width / numBars;
            
            for (let i = 0; i < numBars; i++) {
                let sum = 0;
                for (let j = 0; j < step; j++) {
                    sum += freqArr[i * step + j];
                }
                const value = sum / step / 255;
                const barHeight = value * (height * 0.8);
                
                const hue = (i / numBars) * 280 + 180;
                const x = i * barWidth;
                const y = height - barHeight;
                
                const barGradient = this.waveformCtx.createLinearGradient(x, height, x, y);
                barGradient.addColorStop(0, `hsla(${hue}, 80%, 50%, ${0.8 * alpha})`);
                barGradient.addColorStop(1, `hsla(${hue + 40}, 90%, 70%, ${alpha})`);
                
                this.waveformCtx.fillStyle = barGradient;
                this.waveformCtx.fillRect(x + 1, y, barWidth - 2, barHeight);
                
                if (value > 0.7) {
                    this.waveformCtx.fillStyle = `hsla(${hue + 20}, 100%, 80%, ${value * alpha})`;
                    this.waveformCtx.fillRect(x + 1, y, barWidth - 2, 3);
                }
            }
        }
        
        this.waveformCtx.strokeStyle = `rgba(255, 255, 255, ${0.08 * alpha})`;
        this.waveformCtx.lineWidth = 1;
        for (let i = 1; i < 4; i++) {
            const y = (height / 4) * i;
            this.waveformCtx.beginPath();
            this.waveformCtx.moveTo(0, y);
            this.waveformCtx.lineTo(width, y);
            this.waveformCtx.stroke();
        }
        
        this.waveformCtx.globalAlpha = 1;
    }

    embedWatermark() {
        const userId = this.userIdInput.value.trim();
        if (!userId) {
            this.showModal('错误', '请输入用户ID');
            return;
        }
        
        if (!this.audioBuffer) {
            this.showModal('错误', '请先加载音频文件');
            return;
        }
        
        this.updateStatus('正在嵌入水印，请稍候...');
        this.embedBtn.disabled = true;
        
        setTimeout(() => {
            try {
                const strength = parseInt(this.watermarkStrength.value) / 100;
                const spreadFactor = parseInt(this.spreadFactor.value);
                
                const watermarkedBuffer = SpreadSpectrumWatermark.embed(
                    this.audioBuffer,
                    userId,
                    strength,
                    spreadFactor
                );
                
                this.downloadWav(watermarkedBuffer, userId);
                this.updateStatus('水印嵌入完成，已开始下载');
                
            } catch (e) {
                console.error(e);
                this.updateStatus('水印嵌入失败: ' + e.message);
                this.showModal('错误', '水印嵌入失败: ' + e.message);
            }
            
            this.embedBtn.disabled = false;
        }, 100);
    }

    detectWatermark() {
        if (!this.audioBuffer) {
            this.showModal('错误', '请先加载音频文件');
            return;
        }
        
        this.updateStatus('正在检测水印，请稍候...');
        this.detectBtn.disabled = true;
        
        setTimeout(() => {
            try {
                const spreadFactor = parseInt(this.spreadFactor.value);
                
                const result = SpreadSpectrumWatermark.detect(
                    this.audioBuffer,
                    spreadFactor
                );
                
                if (result.message && result.message.length > 0) {
                    this.showModal('检测结果', 
                        `<strong>检测到的数据:</strong><br>` +
                        `<span style="font-size:1.2em; color:#00dbde;">${this.escapeHtml(result.message.substring(0, 100))}</span><br><br>` +
                        `<small>检测位数: ${result.bitsDetected} bits<br>` +
                        `扩频因子: ${spreadFactor}</small>`
                    );
                } else {
                    this.showModal('检测结果', '未检测到有效的水印数据');
                }
                
                this.updateStatus('水印检测完成');
                
            } catch (e) {
                console.error(e);
                this.updateStatus('水印检测失败: ' + e.message);
                this.showModal('错误', '水印检测失败: ' + e.message);
            }
            
            this.detectBtn.disabled = false;
        }, 100);
    }

    startRecording() {
        if (!this.mediaStreamDest || !this.isPlaying) {
            if (!this.isPlaying) {
                this.updateStatus('请先播放音频再开始录制');
            }
            return;
        }
        
        if (this.isRecording) return;
        
        try {
            this.recordedChunks = [];
            
            let mimeTypes = [
                'audio/webm;codecs=opus',
                'audio/webm',
                'audio/ogg;codecs=opus',
                'audio/mp4'
            ];
            let selectedMimeType = '';
            for (const type of mimeTypes) {
                if (window.MediaRecorder && MediaRecorder.isTypeSupported(type)) {
                    selectedMimeType = type;
                    break;
                }
            }
            
            if (window.MediaRecorder === undefined) {
                throw new Error('当前浏览器不支持 MediaRecorder API');
            }
            
            const options = selectedMimeType ? { mimeType: selectedMimeType } : {};
            this.mediaRecorder = new MediaRecorder(this.mediaStreamDest.stream, options);
            
            this.mediaRecorder.ondataavailable = (e) => {
                if (e.data && e.data.size > 0) {
                    this.recordedChunks.push(e.data);
                }
            };
            
            this.mediaRecorder.onstop = () => {
                const mimeType = this.mediaRecorder.mimeType || 'audio/webm';
                const blob = new Blob(this.recordedChunks, { type: mimeType });
                const userId = this.userIdInput.value.trim() || 'watermark';
                const safeName = userId.replace(/[^\w\-]/g, '_');
                
                let extension = 'webm';
                if (mimeType.includes('mp4')) extension = 'm4a';
                else if (mimeType.includes('ogg')) extension = 'ogg';
                else if (mimeType.includes('wav')) extension = 'wav';
                
                const url = URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                a.download = `realtime_watermarked_${safeName}.${extension}`;
                document.body.appendChild(a);
                a.click();
                document.body.removeChild(a);
                URL.revokeObjectURL(url);
                
                this.updateStatus(`录制完成，已下载 (${extension.toUpperCase()} 格式)`);
            };
            
            this.mediaRecorder.onerror = (e) => {
                console.error('Recording error:', e);
                this.updateStatus('录制出错: ' + (e.error ? e.error.message : '未知错误'));
                this.resetRecordingUI();
            };
            
            this.mediaRecorder.start(100);
            this.isRecording = true;
            this.recordStartTime = Date.now();
            
            this.recordBtn.style.display = 'none';
            this.stopRecordBtn.style.display = 'block';
            this.stopRecordBtn.disabled = false;
            this.recordIndicator.classList.add('recording');
            this.recordStatus.textContent = '录制中...';
            
            this.recordTimerId = setInterval(() => {
                if (this.isRecording) {
                    const elapsed = Math.floor((Date.now() - this.recordStartTime) / 1000);
                    const mins = Math.floor(elapsed / 60).toString().padStart(2, '0');
                    const secs = (elapsed % 60).toString().padStart(2, '0');
                    this.recordTimeEl.textContent = `${mins}:${secs}`;
                }
            }, 250);
            
            this.updateStatus('开始录制带水印的音频...');
            
        } catch (e) {
            console.error(e);
            this.showModal('录制错误', '无法启动录制: ' + e.message);
            this.resetRecordingUI();
        }
    }

    stopRecording() {
        if (!this.isRecording || !this.mediaRecorder) {
            this.resetRecordingUI();
            return;
        }
        
        try {
            if (this.mediaRecorder.state !== 'inactive') {
                this.mediaRecorder.stop();
            }
        } catch (e) {
            console.error('Stop recording error:', e);
        }
        
        this.isRecording = false;
        
        if (this.recordTimerId) {
            clearInterval(this.recordTimerId);
            this.recordTimerId = null;
        }
        
        this.resetRecordingUI();
    }

    resetRecordingUI() {
        this.recordBtn.style.display = 'block';
        this.stopRecordBtn.style.display = 'none';
        this.stopRecordBtn.disabled = true;
        this.recordIndicator.classList.remove('recording');
        this.recordStatus.textContent = '待机中';
        this.recordTimeEl.textContent = '00:00';
    }

    escapeHtml(text) {
        const div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }

    downloadWav(audioBuffer, userId) {
        const numChannels = audioBuffer.numberOfChannels;
        const sampleRate = audioBuffer.sampleRate;
        const numSamples = audioBuffer.length;
        
        const bytesPerSample = 2;
        const dataSize = numChannels * numSamples * bytesPerSample;
        const bufferSize = 44 + dataSize;
        
        const buffer = new ArrayBuffer(bufferSize);
        const view = new DataView(buffer);
        
        this.writeString(view, 0, 'RIFF');
        view.setUint32(4, 36 + dataSize, true);
        this.writeString(view, 8, 'WAVE');
        this.writeString(view, 12, 'fmt ');
        view.setUint32(16, 16, true);
        view.setUint16(20, 1, true);
        view.setUint16(22, numChannels, true);
        view.setUint32(24, sampleRate, true);
        view.setUint32(28, sampleRate * numChannels * bytesPerSample, true);
        view.setUint16(32, numChannels * bytesPerSample, true);
        view.setUint16(34, bytesPerSample * 8, true);
        this.writeString(view, 36, 'data');
        view.setUint32(40, dataSize, true);
        
        const channels = [];
        for (let i = 0; i < numChannels; i++) {
            channels.push(audioBuffer.getChannelData(i));
        }
        
        let offset = 44;
        for (let i = 0; i < numSamples; i++) {
            for (let ch = 0; ch < numChannels; ch++) {
                let sample = Math.max(-1, Math.min(1, channels[ch][i]));
                sample = sample < 0 ? sample * 0x8000 : sample * 0x7FFF;
                view.setInt16(offset, sample, true);
                offset += 2;
            }
        }
        
        const blob = new Blob([buffer], { type: 'audio/wav' });
        const url = URL.createObjectURL(blob);
        
        const a = document.createElement('a');
        a.href = url;
        const safeName = userId.replace(/[^\w\-]/g, '_');
        a.download = `watermarked_${safeName}.wav`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
    }

    writeString(view, offset, string) {
        for (let i = 0; i < string.length; i++) {
            view.setUint8(offset + i, string.charCodeAt(i));
        }
    }

    formatTime(seconds) {
        const mins = Math.floor(seconds / 60);
        const secs = Math.floor(seconds % 60);
        return `${mins}:${secs.toString().padStart(2, '0')}`;
    }

    updateStatus(message) {
        this.statusText.textContent = message;
    }

    showModal(title, message) {
        this.modalTitle.textContent = title;
        this.modalMessage.innerHTML = message;
        this.modal.classList.add('show');
    }
}

document.addEventListener('DOMContentLoaded', () => {
    window.visualizer = new AudioVisualizer();
});
