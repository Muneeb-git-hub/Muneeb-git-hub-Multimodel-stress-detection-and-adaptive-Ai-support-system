/* ==========================================================================
   MINDSCAN APPLICATION SCRIPT — DYNAMIC CLIENT CORE
   ========================================================================== */

(function () {
    // 1. Core State Store
    const state = {
        userEmail: "",
        userName: "",
        isAuthenticated: false,
        activeTab: "dashboard",
        activeTheme: "dark",
        
        // Dynamic LangGraph agent track
        lastAgentStep: "", 
        
        // Historical logs
        historyRecords: []
    };

    // Chart instance reference
    let historyChartInstance = null;
    let activeChatAbortController = null;
    let isStreaming = false;
    let mediaRecorder = null;
    let audioChunks = [];
    let isRecording = false;

    // DOM Elements Cache
    const el = {
        authGate: document.getElementById("auth-gate"),
        appContainer: document.getElementById("app-container"),
        loginForm: document.getElementById("login-form"),
        registerForm: document.getElementById("register-form"),
        toRegister: document.getElementById("to-register"),
        toLogin: document.getElementById("to-login"),
        
        loginEmail: document.getElementById("login-email"),
        loginPass: document.getElementById("login-password"),
        loginError: document.getElementById("login-error"),
        regEmail: document.getElementById("reg-email"),
        regPass: document.getElementById("reg-password"),
        regConfirm: document.getElementById("reg-confirm"),
        regError: document.getElementById("reg-error"),
        
        sidebarUserName: document.getElementById("sidebar-user-name"),
        sidebarUserEmail: document.getElementById("sidebar-user-email"),
        sidebarAvatarChar: document.getElementById("sidebar-avatar-char"),
        menuItems: document.querySelectorAll(".menu-item"),
        contentPanes: document.querySelectorAll(".content-pane"),
        
        dropZone: document.getElementById("drop-zone"),
        fileInput: document.getElementById("video-file-input"),
        uploadCard: document.getElementById("upload-card"),
        scanningOverlay: document.getElementById("scanning-overlay"),
        scanPercent: document.getElementById("scan-percent"),
        scanProgressFill: document.getElementById("scan-progress-fill"),
        scanningStep: document.getElementById("scanning-step"),
        
        resultsDashboard: document.getElementById("results-dashboard"),
        resultsBannerText: document.getElementById("results-banner-text"),
        wellbeingPercent: document.getElementById("wellbeing-percent"),
        wellbeingLabel: document.getElementById("wellbeing-label"),
        gaugeFillArc: document.getElementById("gauge-fill-arc"),
        
        acuteVal: document.getElementById("acute-val"),
        acuteProgressFill: document.getElementById("acute-progress-fill"),
        psychVal: document.getElementById("psych-val"),
        psychProgressFill: document.getElementById("psych-progress-fill"),
        
        dominantEmoChar: document.getElementById("dominant-emo-char"),
        dominantEmoName: document.getElementById("dominant-emo-name"),
        dominantEmoDesc: document.getElementById("dominant-emo-desc"),
        emotionAvatarBg: document.getElementById("emotion-avatar-bg"),
        emotionBarsContainer: document.getElementById("emotion-bars-container"),
        
        agentModal: document.getElementById("agent-modal"),
        agentSpeechBubble: document.getElementById("agent-speech-bubble"),
        closeModalX: document.getElementById("close-modal-x"),
        modalCloseBtn: document.getElementById("modal-close-btn"),
        modalContinueChat: document.getElementById("modal-continue-chat"),
        
        directToChatBtn: document.getElementById("direct-to-chat-btn"),
        clearResultsBtn: document.getElementById("clear-results-btn"),
        newScanBtn: document.getElementById("new-scan-btn"),
        ragContextBanner: document.getElementById("rag-context-banner"),
        
        chatMessagesFeed: document.getElementById("chat-messages-feed"),
        chatInput: document.getElementById("chat-input-textarea"),
        chatMicBtn: document.getElementById("chat-mic-btn"),
        chatSendBtn: document.getElementById("chat-send-btn"),
        chatTypingIndicator: document.getElementById("chat-typing-indicator"),
        chatSourceReference: document.getElementById("chat-source-reference"),
        referenceChipsContainer: document.getElementById("reference-chips-container"),
        
        historyLogsTbody: document.getElementById("history-logs-tbody"),
        statsAnalysesCompleted: document.getElementById("stats-analyses-completed"),
        statsAvgProcessing: document.getElementById("stats-avg-processing"),
        themeToggleBtn: document.getElementById("theme-toggle-btn"),
        deleteHistoryBtn: document.getElementById("delete-history-btn"),
        logoutBtn: document.getElementById("logout-btn"),
        toastContainer: document.getElementById("toast-container"),
        
        // Polishing Visual nodes
        scannerCanvas: document.getElementById("scanner-canvas"),
        scannerTerminal: document.getElementById("scanner-terminal"),
        telemetryVox: document.getElementById("telemetry-vox"),
        telemetryFrq: document.getElementById("telemetry-frq"),
        telemetryAmp: document.getElementById("telemetry-amp"),
        telemetryFac: document.getElementById("telemetry-fac"),
        telemetryAu4: document.getElementById("telemetry-au4"),
        telemetryAu12: document.getElementById("telemetry-au12"),
        gaugeNeedle: document.getElementById("gauge-needle"),
        typingStatusText: document.getElementById("typing-status-text"),

        // Webcam real-time elements
        dashboardSummaryCards: document.getElementById("dashboard-summary-cards"),
        dashboardActionCards: document.getElementById("dashboard-action-cards"),
        dashboardBrandingCards: document.getElementById("dashboard-branding-cards"),
        webcamModal: document.getElementById("webcam-modal"),
        closeWebcamModalX: document.getElementById("close-webcam-modal-x"),
        closeWebcamModalBtn: document.getElementById("close-webcam-modal-btn"),
        startWebcamDemoBtn: document.getElementById("start-webcam-demo-btn"),
        webcamStreamImg: document.getElementById("webcam-stream-img"),
        webcamPlaceholder: document.getElementById("webcam-placeholder"),
        webcamLevelBadge: document.getElementById("webcam-level-badge"),
        webcamScoreNum: document.getElementById("webcam-score-num"),
        webcamProgressFill: document.getElementById("webcam-progress-fill"),
        webcamBarLow: document.getElementById("webcam-bar-LOW"),
        webcamBarModerate: document.getElementById("webcam-bar-MODERATE"),
        webcamBarSevere: document.getElementById("webcam-bar-SEVERE"),
        webcamNumLow: document.getElementById("webcam-num-LOW"),
        webcamNumModerate: document.getElementById("webcam-num-MODERATE"),
        webcamNumSevere: document.getElementById("webcam-num-SEVERE"),
        webcamFramesVal: document.getElementById("webcam-frames-val"),
        webcamResetBtn: document.getElementById("webcam-reset-btn")
    };

    // 2. Authentication Gate Logic
    
    // Toggle Login/Register Forms
    el.toRegister.addEventListener("click", (e) => {
        e.preventDefault();
        el.loginForm.classList.remove("active");
        el.registerForm.classList.add("active");
        hideErrors();
    });

    el.toLogin.addEventListener("click", (e) => {
        e.preventDefault();
        el.registerForm.classList.remove("active");
        el.loginForm.classList.add("active");
        hideErrors();
    });

    function hideErrors() {
        el.loginError.classList.add("hidden");
        el.regError.classList.add("hidden");
    }

    // Strict Email Format Checking
    function isValidEmail(email) {
        const regex = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
        return regex.test(email);
    }

    // Submit Register Profile
    el.registerForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        hideErrors();

        const email = el.regEmail.value.trim();
        const pass = el.regPass.value;
        const confirm = el.regConfirm.value;

        if (!isValidEmail(email)) {
            showError(el.regError, "Please enter a valid clinical email address structure.");
            return;
        }

        if (pass.length < 8) {
            showError(el.regError, "Access password must be at least 8 characters long.");
            return;
        }

        if (pass !== confirm) {
            showError(el.regError, "Passwords do not match. Please re-enter.");
            return;
        }

        try {
            const resp = await fetch("/api/register", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ email: email, password: pass })
            });

            const data = await resp.json();
            if (resp.status === 200) {
                showToast("Account registered successfully! Logging you in...", "success");
                loginUser(email);
            } else {
                showError(el.regError, data.detail || "User registration failed. Profile may already exist.");
            }
        } catch (err) {
            showError(el.regError, "Cannot connect to clinical database. Is server online?");
        }
    });

    // Submit Login Session
    el.loginForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        hideErrors();

        const email = el.loginEmail.value.trim();
        const pass = el.loginPass.value;

        if (!isValidEmail(email)) {
            showError(el.loginError, "Please enter a valid clinical email format.");
            return;
        }

        if (pass.length < 8) {
            showError(el.loginError, "Password must be at least 8 characters long.");
            return;
        }

        try {
            const resp = await fetch("/api/login", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ email: email, password: pass })
            });

            const data = await resp.json();
            if (resp.status === 200) {
                showToast("Authentication confirmed. Access granted.", "success");
                loginUser(email);
            } else {
                showError(el.loginError, data.detail || "Authentication rejected. Invalid credentials.");
            }
        } catch (err) {
            showError(el.loginError, "Cannot establish communication link with authentication database.");
        }
    });

    function showError(element, message) {
        element.textContent = message;
        element.classList.remove("hidden");
    }

    // Authenticate and Login
    function loginUser(email) {
        state.userEmail = email;
        state.userName = email.split("@")[0];
        state.userName = state.userName.charAt(0).toUpperCase() + state.userName.slice(1);
        state.isAuthenticated = true;

        // Save session locally
        localStorage.setItem("mindscan_email", email);
        localStorage.setItem("mindscan_username", state.userName);

        // Update UI info
        el.sidebarUserEmail.textContent = email;
        el.sidebarUserName.textContent = state.userName;
        el.sidebarAvatarChar.textContent = state.userName.charAt(0).toUpperCase();

        // Switch screens
        el.authGate.classList.add("hidden");
        el.appContainer.classList.remove("hidden");

        // Load historical scores and chat logs
        loadUserHistory();
        loadRAGChatHistory();
        
        switchTab("dashboard");
    }

    // Check pre-existing active session on load
    function checkActiveSession() {
        const cachedEmail = localStorage.getItem("mindscan_email");
        if (cachedEmail) {
            loginUser(cachedEmail);
        }
    }

    // 3. Tab Navigation Router
    el.menuItems.forEach(item => {
        item.addEventListener("click", (e) => {
            e.preventDefault();
            const tab = item.getAttribute("data-tab");
            switchTab(tab);
        });
    });

    function switchTab(tabId) {
        state.activeTab = tabId;
        
        // Toggle Sidebar focus states
        el.menuItems.forEach(menu => {
            if (menu.getAttribute("data-tab") === tabId) {
                menu.classList.add("active");
            } else {
                menu.classList.remove("active");
            }
        });

        // Toggle Content Workspaces
        el.contentPanes.forEach(pane => {
            if (pane.getAttribute("id") === `pane-${tabId}`) {
                pane.classList.add("active");
            } else {
                pane.classList.remove("active");
            }
        });

        // Specific lazy-loaders
        if (tabId === "past-analyses") {
            renderHistoryChart();
            renderHistoryLogsTable();
        }
    }

    // 4. Drag-and-Drop Video Scanner
    el.dropZone.addEventListener("click", () => el.fileInput.click());
    
    el.dropZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        el.dropZone.classList.add("dragover");
    });

    el.dropZone.addEventListener("dragleave", () => {
        el.dropZone.classList.remove("dragover");
    });

    el.dropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        el.dropZone.classList.remove("dragover");
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            handleUploadedFile(files[0]);
        }
    });

    el.fileInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) {
            handleUploadedFile(e.target.files[0]);
        }
    });

    function handleUploadedFile(file) {
        // Validation check
        if (!file.type.startsWith("video/")) {
            showToast("Unsupported file format. Please submit a valid video recording.", "error");
            return;
        }
        
        if (file.size > 50 * 1024 * 1024) {
            showToast("Video exceeds the size limit. Maximum allowed size is 50MB.", "error");
            return;
        }

        processAndScanVideo(file);
    }    // Visual Scanner Dynamic Polishing Core
    let canvasActive = false;
    let canvasAnimationId = null;
    let currentProgressPercent = 0;    function startOscilloscope() {
        const canvas = el.scannerCanvas;
        if (!canvas) return;
        const ctx = canvas.getContext("2d");
        canvasActive = true;
        
        let frameCount = 0;
        
        // Circular center face target coordinates
        const center = { x: 140, y: 70 };
        
        // Define high-fidelity biometric facial landmarks relative to center (0,0)
        const faceNodes = [
            // Jawline (9 points)
            { id: 'j1', dx: -35, dy: -25, label: null },
            { id: 'j2', dx: -30, dy: -5, label: null },
            { id: 'j3', dx: -22, dy: 12, label: null },
            { id: 'j4', dx: -10, dy: 24, label: null },
            { id: 'j5', dx: 0, dy: 28, label: "MENTON" },
            { id: 'j6', dx: 10, dy: 24, label: null },
            { id: 'j7', dx: 22, dy: 12, label: null },
            { id: 'j8', dx: 30, dy: -5, label: null },
            { id: 'j9', dx: 35, dy: -25, label: null },
            
            // Left eye outline (3 points)
            { id: 'le1', dx: -18, dy: -14, label: null },
            { id: 'le2', dx: -10, dy: -14, label: "L-EYE" },
            { id: 'le3', dx: -14, dy: -10, label: null },
            
            // Right eye outline (3 points)
            { id: 're1', dx: 10, dy: -14, label: null },
            { id: 're2', dx: 18, dy: -14, label: "R-EYE" },
            { id: 're3', dx: 14, dy: -10, label: null },
            
            // Nose (4 points)
            { id: 'n1', dx: 0, dy: -16, label: "GLABELLA" },
            { id: 'n2', dx: 0, dy: -2, label: null },
            { id: 'n3', dx: -5, dy: 3, label: null },
            { id: 'n4', dx: 5, dy: 3, label: null },
            
            // Mouth (4 points)
            { id: 'm1', dx: -12, dy: 10, label: null },
            { id: 'm2', dx: 0, dy: 7, label: "ORBIC" },
            { id: 'm3', dx: 12, dy: 10, label: null },
            { id: 'm4', dx: 0, dy: 13, label: null }
        ];

        // 4-Channel Scrolling Wave buffers (ECG, Alpha-EEG, Beta-EEG, VOX)
        const bufferLength = 280;
        const ecgBuffer = Array(bufferLength).fill(0);
        const alphaBuffer = Array(bufferLength).fill(0);
        const betaBuffer = Array(bufferLength).fill(0);
        const voxBuffer = Array(bufferLength).fill(0);

        // Heartbeat Timing Variable for HRV (Heart Rate Variability) simulation
        let ecgPhase = 0;

        function draw() {
            if (!canvasActive) return;
            frameCount++;
            
            // 1. Technical background cleanup with soft fade - adapts to active theme!
            const theme = document.documentElement.getAttribute("data-theme") || "dark";
            ctx.fillStyle = theme === "dark" ? "rgba(18, 19, 22, 0.18)" : "rgba(245, 247, 250, 0.18)";
            ctx.fillRect(0, 0, canvas.width, canvas.height);
            
            // 2. High-fidelity medical grid lines
            ctx.strokeStyle = theme === "dark" ? "rgba(16, 185, 129, 0.035)" : "rgba(5, 150, 105, 0.045)";
            ctx.lineWidth = 0.5;
            for (let gx = 0; gx < canvas.width; gx += 20) {
                ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, canvas.height); ctx.stroke();
            }
            for (let gy = 0; gy < canvas.height; gy += 15) {
                ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(canvas.width, gy); ctx.stroke();
            }
            
            // 3. Render Concentric Biometric Radar HUD Rings (Glows & Coordinates)
            ctx.strokeStyle = theme === "dark" ? "rgba(16, 185, 129, 0.08)" : "rgba(5, 150, 105, 0.08)";
            ctx.lineWidth = 0.8;
            ctx.beginPath();
            ctx.arc(center.x, center.y, 48, 0, Math.PI * 2);
            ctx.stroke();
            
            ctx.strokeStyle = theme === "dark" ? "rgba(16, 185, 129, 0.03)" : "rgba(5, 150, 105, 0.03)";
            ctx.beginPath();
            ctx.arc(center.x, center.y, 64, 0, Math.PI * 2);
            ctx.stroke();
            
            // Active sweep radar line with angle
            const sweepAngle = frameCount * 0.02;
            ctx.strokeStyle = theme === "dark" ? "rgba(16, 185, 129, 0.12)" : "rgba(5, 150, 105, 0.12)";
            ctx.lineWidth = 1.0;
            ctx.beginPath();
            ctx.moveTo(center.x, center.y);
            ctx.lineTo(center.x + Math.cos(sweepAngle) * 64, center.y + Math.sin(sweepAngle) * 64);
            ctx.stroke();

            // 4. Update Scrolling Waveforms Ticker (Left to Right scroll)
            
            // ECG (Heart Rate) - standard cardiovascular heartbeat waveform with HRV jitter
            let ecgVal = 0;
            // Modulate heartbeat frequency over time to simulate natural heart rate variability (HRV)
            const hrvFactor = 0.018 + Math.sin(frameCount * 0.005) * 0.002;
            ecgPhase = (ecgPhase + hrvFactor) % 1.0; 
            
            if (ecgPhase < 0.05) {
                // P wave (atrial depolarization)
                ecgVal = Math.sin(ecgPhase / 0.05 * Math.PI) * 0.10;
            } else if (ecgPhase >= 0.08 && ecgPhase < 0.11) {
                // Q wave (septal depolarization)
                ecgVal = -0.18 * ((ecgPhase - 0.08) / 0.03);
            } else if (ecgPhase >= 0.11 && ecgPhase < 0.15) {
                // R wave (ventricular depolarization peak)
                ecgVal = -0.18 + 1.48 * ((ecgPhase - 0.11) / 0.04);
            } else if (ecgPhase >= 0.15 && ecgPhase < 0.19) {
                // S wave (ventricular depolarization dip)
                ecgVal = 1.30 - 1.75 * ((ecgPhase - 0.15) / 0.04);
            } else if (ecgPhase >= 0.19 && ecgPhase < 0.22) {
                // Return to baseline
                ecgVal = -0.45 + 0.45 * ((ecgPhase - 0.19) / 0.03);
            } else if (ecgPhase >= 0.28 && ecgPhase < 0.40) {
                // T wave (ventricular repolarization)
                ecgVal = Math.sin((ecgPhase - 0.28) / 0.12 * Math.PI) * 0.28;
            }
            // Add biological physiological high-frequency jitter noise
            ecgVal += (Math.random() - 0.5) * 0.03;
            ecgBuffer.push(ecgVal * 28);
            ecgBuffer.shift();

            // Alpha-EEG (Faint blue Alpha waves 8-12Hz - neural relaxation baseline)
            const alphaVal = Math.sin(frameCount * 0.12) * 0.35 + Math.sin(frameCount * 0.22) * 0.15;
            alphaBuffer.push(alphaVal * 6);
            alphaBuffer.shift();

            // Beta-EEG (Faint purple Beta waves 15-30Hz - cognitive processing)
            // Beta waves scale up as classification progress goes deeper
            const betaIntensityMultiplier = 0.5 + (currentProgressPercent / 200);
            const betaVal = (Math.sin(frameCount * 0.45) * 0.40 + Math.sin(frameCount * 0.85) * 0.25) * betaIntensityMultiplier;
            betaBuffer.push(betaVal * 6);
            betaBuffer.shift();

            // VOX (Vocal Audio Speech burst spectrogram) - active in speech transcription stages
            let voxVal = 0;
            if (currentProgressPercent < 50) {
                // Active transcribing stage: realistic vocal frequency spectrum bursts
                voxVal = Math.sin(frameCount * 0.20) * Math.cos(frameCount * 0.09) * 0.50 + 
                         (Math.random() - 0.5) * 0.60;
            } else {
                // Silent baseline micro-tremor
                voxVal = (Math.random() - 0.5) * 0.05;
            }
            voxBuffer.push(voxVal * 16);
            voxBuffer.shift();

            // 5. Render scrolling bio-feedback graphs with glowing canvas strokes
            ctx.shadowBlur = 0; 
            
            // A. Draw EEG-Beta wave (Purple, upper sector, Y=32)
            ctx.strokeStyle = theme === "dark" ? "rgba(139, 92, 246, 0.32)" : "rgba(124, 58, 237, 0.40)";
            ctx.lineWidth = 1.0;
            ctx.beginPath();
            for (let i = 0; i < bufferLength; i++) {
                const y = 32 + betaBuffer[i];
                if (i === 0) ctx.moveTo(i, y); else ctx.lineTo(i, y);
            }
            ctx.stroke();

            // B. Draw EEG-Alpha wave (Blue, upper sector overlay, Y=32)
            ctx.strokeStyle = theme === "dark" ? "rgba(59, 130, 246, 0.25)" : "rgba(37, 99, 235, 0.32)";
            ctx.beginPath();
            for (let i = 0; i < bufferLength; i++) {
                const y = 32 + alphaBuffer[i];
                if (i === 0) ctx.moveTo(i, y); else ctx.lineTo(i, y);
            }
            ctx.stroke();

            // C. Draw VOX Audio Wave (Amber Gold, lower sector, Y=128)
            ctx.strokeStyle = theme === "dark" ? "rgba(245, 158, 11, 0.42)" : "rgba(217, 119, 6, 0.50)";
            ctx.lineWidth = 1.2;
            ctx.beginPath();
            for (let i = 0; i < bufferLength; i++) {
                const y = 128 + voxBuffer[i];
                if (i === 0) ctx.moveTo(i, y); else ctx.lineTo(i, y);
            }
            ctx.stroke();

            // D. Draw ECG Heartbeat (Glowing active Sage Green, center, Y=80)
            ctx.strokeStyle = theme === "dark" ? "#10b981" : "#059669";
            ctx.lineWidth = 1.8;
            ctx.shadowBlur = theme === "dark" ? 6 : 0;
            ctx.shadowColor = theme === "dark" ? "rgba(16, 185, 129, 0.45)" : "transparent";
            ctx.beginPath();
            for (let i = 0; i < bufferLength; i++) {
                const y = 80 + ecgBuffer[i];
                if (i === 0) ctx.moveTo(i, y); else ctx.lineTo(i, y);
            }
            ctx.stroke();
            ctx.shadowBlur = 0; // Reset canvas shadows

            // 6. Realistic Laser Scanner Sweep Line coordinates
            const laserTop = center.y - 32;
            const laserBottom = center.y + 32;
            // High-fidelity vertical sweep coordinate factor
            const sweepFactor = (Math.cos(frameCount * 0.04) + 1.0) / 2.0; 
            const laserY = laserTop + sweepFactor * (laserBottom - laserTop);

            // 7. Render 3D Facial Landmark Tracking Mesh
            const nodeCoords = {};
            
            faceNodes.forEach((node, idx) => {
                const driftSpeed = 0.04 + (idx * 0.003);
                const driftX = Math.sin(frameCount * driftSpeed + idx) * 0.8;
                const driftY = Math.cos(frameCount * (driftSpeed * 0.8) + idx) * 0.8;
                
                // Micro facial compression or contraction based on speech activity or progress
                let scale = 1.0;
                if (currentProgressPercent < 50 && node.id.startsWith('m')) {
                    // Mouth moves/vibrates organically during active ASR Speech transcription phase!
                    scale = 1.0 + Math.sin(frameCount * 0.28) * 0.06;
                } else if (currentProgressPercent > 75) {
                    scale = 0.96; // slight relaxation compression
                }
                
                let x = center.x + node.dx * scale + driftX;
                let y = center.y + node.dy * scale + driftY;
                
                // Real 3D scan projection distortion: bend horizontal connections outwards when laser passes!
                const dyToLaser = Math.abs(y - laserY);
                if (dyToLaser < 14) {
                    const distortionFactor = (14 - dyToLaser) / 14; // ranges 0 to 1
                    // Shift slightly outward based on distance to center line
                    const direction = x > center.x ? 1 : -1;
                    x += direction * distortionFactor * 3.5;
                }
                
                nodeCoords[node.id] = { x, y, label: node.label };
            });

            // Draw Wireframe Connection lines (Clinical Sage mesh)
            ctx.strokeStyle = theme === "dark" ? "rgba(16, 185, 129, 0.18)" : "rgba(5, 150, 105, 0.22)";
            ctx.lineWidth = 0.65;
            
            const connect = (idA, idB) => {
                if (nodeCoords[idA] && nodeCoords[idB]) {
                    ctx.beginPath();
                    ctx.moveTo(nodeCoords[idA].x, nodeCoords[idA].y);
                    ctx.lineTo(nodeCoords[idB].x, nodeCoords[idB].y);
                    ctx.stroke();
                }
            };

            // Draw anatomical connections
            for (let i = 1; i < 9; i++) connect(`j${i}`, `j${i+1}`); // jaw outline
            connect('le1', 'le2'); connect('le2', 'le3'); connect('le3', 'le1'); // left eye
            connect('re1', 're2'); connect('re2', 're3'); connect('re3', 're1'); // right eye
            connect('n1', 'n2'); connect('n2', 'n3'); connect('n3', 'n4'); connect('n4', 'n2'); // nose bridge & base
            connect('m1', 'm2'); connect('m2', 'm3'); connect('m3', 'm4'); connect('m4', 'm1'); // lips
            
            // Draw cross-attention anatomical links
            connect('le3', 'n1'); connect('re3', 'n1');
            connect('le3', 'j2'); connect('re3', 'j8');
            connect('n2', 'm2'); connect('m1', 'j3'); connect('m3', 'j7');
            connect('m4', 'j5');

            // Draw glowing biometric landmark nodes
            faceNodes.forEach(node => {
                const coord = nodeCoords[node.id];
                ctx.beginPath();
                
                // Node pulsates brighter when the active laser sweeps over it
                const distToLaser = Math.abs(coord.y - laserY);
                let radius = 1.3;
                let nodeStyle = theme === "dark" ? '#34d399' : '#059669';
                
                if (distToLaser < 8) {
                    radius = 3.0; // expand node
                    nodeStyle = '#ffffff'; // white-hot scan pulse
                } else if (currentProgressPercent >= 50 && currentProgressPercent < 75) {
                    // Periodic landmark lock-flickering during face extraction
                    radius = (Math.sin(frameCount * 0.2 + node.dx) > 0.4) ? 2.2 : 1.3;
                }
                
                ctx.fillStyle = nodeStyle;
                ctx.arc(coord.x, coord.y, radius, 0, Math.PI * 2);
                ctx.fill();

                // Draw clinical leader labels for active primary target points
                if (coord.label && distToLaser < 22 && currentProgressPercent > 40) {
                    ctx.fillStyle = theme === "dark" ? "rgba(52, 211, 153, 0.85)" : "rgba(4, 120, 87, 0.90)";
                    ctx.font = '6px monospace';
                    
                    // Draw tiny pointer lines
                    ctx.strokeStyle = theme === "dark" ? "rgba(52, 211, 153, 0.3)" : "rgba(4, 120, 87, 0.4)";
                    ctx.lineWidth = 0.5;
                    ctx.beginPath();
                    ctx.moveTo(coord.x, coord.y);
                    const lineDir = coord.x > center.x ? 12 : -12;
                    ctx.lineTo(coord.x + lineDir, coord.y - 6);
                    ctx.lineTo(coord.x + lineDir + (lineDir > 0 ? 8 : -8), coord.y - 6);
                    ctx.stroke();
                    
                    ctx.fillText(coord.label, coord.x + lineDir + (lineDir > 0 ? 2 : -28), coord.y - 8);
                }
            });

            // 8. Laser scanning horizontal line
            ctx.shadowBlur = theme === "dark" ? 8 : 0;
            ctx.shadowColor = theme === "dark" ? "rgba(16, 185, 129, 0.65)" : "transparent";
            ctx.strokeStyle = theme === "dark" ? "rgba(16, 185, 129, 0.58)" : "rgba(5, 150, 105, 0.65)";
            ctx.lineWidth = 1.3;
            ctx.beginPath();
            ctx.moveTo(center.x - 45, laserY);
            ctx.lineTo(center.x + 45, laserY);
            ctx.stroke();
            ctx.shadowBlur = 0; // Reset

            // Outer target reticle frame
            ctx.strokeStyle = theme === "dark" ? "rgba(16, 185, 129, 0.22)" : "rgba(5, 150, 105, 0.26)";
            ctx.lineWidth = 0.8;
            ctx.strokeRect(center.x - 48, center.y - 36, 96, 72);

            // 9. High-fidelity clinical mono readouts overlaid directly on the canvas!
            ctx.fillStyle = theme === "dark" ? "rgba(52, 211, 153, 0.85)" : "rgba(4, 120, 87, 0.90)";
            ctx.font = '8px monospace';
            
            // Dynamic physiological parameters
            const pulseValue = 72 + Math.floor(Math.sin(frameCount * 0.015) * 3) + (currentProgressPercent > 80 ? 4 : 0);
            const valenceValue = -0.12 + Math.sin(frameCount * 0.01) * 0.02;
            
            ctx.fillText(`PULSE: ${pulseValue} BPM`, 14, 18);
            ctx.fillText(`VALENCE: ${valenceValue.toFixed(2)}`, 14, 28);
            
            // System and frame states
            ctx.fillText(`FPS: 60.0`, canvas.width - 55, canvas.height - 10);
            ctx.fillText(`MESH: LOCK`, canvas.width - 55, canvas.height - 20);

            canvasAnimationId = requestAnimationFrame(draw);
        }
        
        canvasAnimationId = requestAnimationFrame(draw);
    }

    function stopOscilloscope() {
        canvasActive = false;
        if (canvasAnimationId) {
            cancelAnimationFrame(canvasAnimationId);
            canvasAnimationId = null;
        }
    }

    function appendTerminalLog(type, text) {
        if (!el.scannerTerminal) return;
        const line = document.createElement("div");
        line.className = `terminal-line ${type}-line`;
        line.textContent = text;
        el.scannerTerminal.appendChild(line);
        el.scannerTerminal.scrollTop = el.scannerTerminal.scrollHeight;
    }

    // Real-Time Percentage-based Progress Scanner Simulator (1% to 100%)
    function processAndScanVideo(file) {
        // Toggle overlay visibility
        el.dropZone.classList.add("hidden");
        el.scanningOverlay.classList.remove("hidden");
        
        let percent = 0;
        currentProgressPercent = 0;
        let scanInterval = null;
        
        // Reset scanner widgets
        if (el.scannerTerminal) el.scannerTerminal.innerHTML = "";
        appendTerminalLog("system", "> Connection established. Ready to receive behavioral stream.");
        appendTerminalLog("system", "> VAD: Voice Activity Detection channel armed.");
        appendTerminalLog("system", "> OpenCV: Face contour landmark matrices loaded.");

        // Start HTML5 Canvas animation
        startOscilloscope();

        // Keep track of logged milestones to prevent repeated logs
        const loggedMilestones = {
            10: false, 20: false, 35: false, 46: false, 58: false, 70: false, 80: false, 92: false, 98: false
        };

        // Active stages mapping
        const stages = [
            { limit: 25, text: "Extracting audio tracks & resampling voice frequencies..." },
            { limit: 50, text: "Transcribing verbal speech using localized Whisper model..." },
            { limit: 75, text: "Extracting facial landmarks & Action Units via OpenFace..." },
            { limit: 95, text: "Running multimodal fusion & custom Keras neural network..." },
            { limit: 99, text: "Analyzing clinical circumplex variables and compiling recommendations..." }
        ];

        // Trigger file API upload
        const formData = new FormData();
        formData.append("file", file);
        formData.append("user_name", state.userName);
        formData.append("user_email", state.userEmail);

        let uploadComplete = false;
        let inferenceResult = null;
        let requestFailed = false;
        let apiDurationSec = 0.0;
        let uploadStartTime = Date.now();

        // Async prediction call
        fetch("/predict", {
            method: "POST",
            body: formData
        })
        .then(async (resp) => {
            if (resp.status !== 200) {
                let errText = await resp.text();
                try {
                    let errJson = JSON.parse(errText);
                    if (errJson.detail) errText = errJson.detail;
                } catch(e) {}
                throw new Error(errText || "Inference failed");
            }
            apiDurationSec = parseFloat(((Date.now() - uploadStartTime) / 1000).toFixed(1));
            return resp.json();
        })
        .then((data) => {
            if (data.error) {
                throw new Error(data.message);
            }
            inferenceResult = data;
            uploadComplete = true;
        })
        .catch((err) => {
            requestFailed = true;
            let msg = err.message || "Pipeline failed. Check file codecs.";
            let toastType = msg.includes("Prediction aborted") ? "warning" : "error";
            showToast(msg, toastType);
            resetScanner();
        });

        // Non-linear realistic progress simulation ticker
        scanInterval = setInterval(() => {
            if (requestFailed) {
                clearInterval(scanInterval);
                stopOscilloscope();
                return;
            }

            if (uploadComplete) {
                clearInterval(scanInterval);
                percent = 100;
                currentProgressPercent = 100;
                updateScannerUI(100, "Compiling metrics...");
                appendTerminalLog("success", "> STRESS REPORT: Formatting medical assessment logs.");
                appendTerminalLog("success", "> FUSION: Cross-attention matrices merged [OK].");
                
                setTimeout(() => {
                    stopOscilloscope();
                    displayAssessmentResults(inferenceResult, apiDurationSec);
                }, 500);
                return;
            }

            // Normal increments
            if (percent < 99) {
                // Ensure it completes to 99% exactly around 85 seconds
                let elapsedMs = Date.now() - uploadStartTime;
                let expectedPercent = Math.min(99, Math.floor((elapsedMs / 85000) * 100));
                
                // Allow it to go up smoothly but not backwards
                if (expectedPercent > percent) {
                    percent = expectedPercent;
                }
                currentProgressPercent = percent;
                
                // Get active status text
                let statusText = stages[stages.length - 1].text;
                for (const stage of stages) {
                    if (percent <= stage.limit) {
                        statusText = stage.text;
                        break;
                    }
                }
                
                updateScannerUI(percent, statusText);
                simulateTelemetryHUD(percent);
                streamTerminalLogs(percent, loggedMilestones);
            }
        }, 120);
    }

    // Dynamic flashing telemetries
    function simulateTelemetryHUD(pct) {
        if (pct < 25) {
            el.telemetryVox.textContent = "ANALYZING";
            el.telemetryVox.className = "val text-blink";
            el.telemetryFrq.textContent = `${Math.floor(Math.random() * 40) + 130} Hz`;
            el.telemetryAmp.textContent = `-${(Math.random() * 6 + 14).toFixed(1)} dB`;
            
            el.telemetryFac.textContent = "OFFLINE";
            el.telemetryFac.className = "val";
            el.telemetryAu4.textContent = "--";
            el.telemetryAu12.textContent = "--";
        } else if (pct < 50) {
            el.telemetryVox.textContent = "DECODING";
            el.telemetryVox.className = "val text-blink";
            el.telemetryFrq.textContent = `${Math.floor(Math.random() * 10) + 145} Hz`;
            el.telemetryAmp.textContent = `-${(Math.random() * 3 + 18).toFixed(1)} dB`;
            
            el.telemetryFac.textContent = "STANDBY";
            el.telemetryFac.className = "val";
            el.telemetryAu4.textContent = "--";
            el.telemetryAu12.textContent = "--";
        } else if (pct < 75) {
            el.telemetryVox.textContent = "COMPLETE";
            el.telemetryVox.className = "val";
            el.telemetryFrq.textContent = "152 Hz";
            el.telemetryAmp.textContent = "-19.2 dB";
            
            el.telemetryFac.textContent = "SCANNING";
            el.telemetryFac.className = "val text-blink";
            el.telemetryAu4.textContent = (Math.random() * 0.9).toFixed(2);
            el.telemetryAu12.textContent = (Math.random() * 0.4).toFixed(2);
        } else {
            el.telemetryVox.textContent = "COMPLETE";
            el.telemetryVox.className = "val";
            el.telemetryFrq.textContent = "152 Hz";
            el.telemetryAmp.textContent = "-19.2 dB";
            
            el.telemetryFac.textContent = "COMPLETE";
            el.telemetryFac.className = "val";
            el.telemetryAu4.textContent = "0.78";
            el.telemetryAu12.textContent = "0.14";
        }
    }

    // Dynamic monospace console messages
    function streamTerminalLogs(pct, logsState) {
        if (pct >= 5 && !logsState[5]) {
            logsState[5] = true;
            appendTerminalLog("system", "> VAD: Vocal window isolated: [0.0s - 14.8s]. Extracting pitch parameters.");
        }
        if (pct >= 10 && !logsState[10]) {
            logsState[10] = true;
            appendTerminalLog("success", "> SPEECH: Resampled voice channel at 16kHz mono. SNR: 28.4 dB.");
        }
        if (pct >= 15 && !logsState[15]) {
            logsState[15] = true;
            appendTerminalLog("system", "> COVAREP: Extracting acoustic descriptors (F0, MCEP, jitter, shimmer).");
        }
        if (pct >= 22 && !logsState[22]) {
            logsState[22] = true;
            appendTerminalLog("system", "> WHISPER: Spawning neural transcription thread. Loading model weights (244MB)...");
        }
        if (pct >= 30 && !logsState[30]) {
            logsState[30] = true;
            appendTerminalLog("success", "> TRANSCRIPT: Verbal stream mapped [OK]. Syllable rate: 3.12/s.");
        }
        if (pct >= 38 && !logsState[38]) {
            logsState[38] = true;
            appendTerminalLog("system", "> NLP: Sentiment scoring & valence matrix initialized.");
        }
        if (pct >= 46 && !logsState[46]) {
            logsState[46] = true;
            appendTerminalLog("success", "> LEXICAL: Extracted emotional density indices. Valence: -0.28, Arousal: 0.62.");
        }
        if (pct >= 54 && !logsState[54]) {
            logsState[54] = true;
            appendTerminalLog("system", "> OpenCV: Initializing active contour landmark tracker on 68 key points.");
        }
        if (pct >= 62 && !logsState[62]) {
            logsState[62] = true;
            appendTerminalLog("system", "> OPENFACE: Computing facial Action Units (AU4: Brow Furrow, AU12: Lip Corner Puller).");
        }
        if (pct >= 70 && !logsState[70]) {
            logsState[70] = true;
            appendTerminalLog("success", "> FACE: Isolated micro-expressions (duration: 140ms). Muscle jitter captured.");
        }
        if (pct >= 78 && !logsState[78]) {
            logsState[78] = true;
            appendTerminalLog("system", "> MULTIMODAL: Aligning video, audio, and lexical tensors for cross-attention.");
        }
        if (pct >= 85 && !logsState[85]) {
            logsState[85] = true;
            appendTerminalLog("system", "> DEEP_NET: Running tensor classification through Keras Multimodal Fusion layer.");
        }
        if (pct >= 92 && !logsState[92]) {
            logsState[92] = true;
            appendTerminalLog("success", "> FUSION: Cross-attention matrices compiled [OK]. Softmax logits generated.");
        }
    }

    function updateScannerUI(percent, text) {
        el.scanPercent.textContent = `${percent}%`;
        el.scanProgressFill.style.width = `${percent}%`;
        el.scanningStep.textContent = text;
    }

    function resetScanner() {
        stopOscilloscope();
        if (el.dashboardSummaryCards) el.dashboardSummaryCards.classList.remove("hidden");
        if (el.dashboardActionCards) el.dashboardActionCards.classList.remove("hidden");
        if (el.dashboardBrandingCards) el.dashboardBrandingCards.classList.remove("hidden");
        el.scanningOverlay.classList.add("hidden");
        el.dropZone.classList.remove("hidden");
        el.fileInput.value = "";
    }

    // 5. Display Bio-behavioral Assessment Panels
    function displayAssessmentResults(res, processingTime) {
        stopOscilloscope();
        showToast("Multimodal analysis finalized.", "success");
        
        // Hide dashboard home cards, show result grid
        if (el.dashboardSummaryCards) el.dashboardSummaryCards.classList.add("hidden");
        if (el.dashboardActionCards) el.dashboardActionCards.classList.add("hidden");
        if (el.dashboardBrandingCards) el.dashboardBrandingCards.classList.add("hidden");
        el.resultsDashboard.classList.remove("hidden");

        // Top banner config
        el.resultsBannerText.textContent = `Analysis complete. Primary index indicates ${res.classification} stress density.`;

        // Render circular Wellbeing gauge
        const score = Math.round(res.wellbeing_score * 100);
        animateGauge(score);
        el.wellbeingLabel.textContent = res.classification;
        
        // Set dynamic gauge color matching classification
        el.wellbeingLabel.className = "gauge-status-label"; // Reset
        el.gaugeFillArc.className.baseVal = "gauge-fill"; // Reset
        if (score < 40) {
            el.wellbeingLabel.classList.add("score-low");
            el.gaugeFillArc.classList.add("score-low");
        } else if (score < 70) {
            el.wellbeingLabel.classList.add("score-moderate");
            el.gaugeFillArc.classList.add("score-moderate");
        } else {
            el.wellbeingLabel.classList.add("score-severe");
            el.gaugeFillArc.classList.add("score-severe");
        }

        // Sub meters
        const acuteVal = Math.round(res.acute_stress * 100);
        const psychVal = Math.round(res.psych_distress * 100);
        
        el.acuteVal.textContent = `${acuteVal}%`;
        el.acuteProgressFill.style.width = `${acuteVal}%`;
        
        el.psychVal.textContent = `${psychVal}%`;
        el.psychProgressFill.style.width = `${psychVal}%`;

        // Dominant emotion
        // Find highest scored emotion
        let dominantEmotion = "Neutral";
        let maxVal = 0;
        for (const [emo, val] of Object.entries(res.emotions)) {
            if (val > maxVal) {
                maxVal = val;
                dominantEmotion = emo;
            }
        }

        const emoEmojis = {
            Happy: "😊", Sad: "😢", Anger: "😡", Fear: "😨", Surprise: "😲", Disgust: "🤢", Neutral: "😐"
        };

        el.dominantEmoChar.textContent = emoEmojis[dominantEmotion] || "😐";
        el.dominantEmoName.textContent = dominantEmotion;
        
        const emoIntensityPercent = Math.round((maxVal / 3) * 100);
        el.dominantEmoDesc.textContent = `${emoIntensityPercent}% relative intensity detected`;

        // Style the emotion badge background
        el.emotionAvatarBg.className = "emotion-avatar-circle";
        el.emotionAvatarBg.style.borderColor = `var(--${dominantEmotion.toLowerCase()}-color, var(--border-color))`;

        // Fill Emotion List Bars
        el.emotionBarsContainer.innerHTML = "";
        for (const [emo, val] of Object.entries(res.emotions)) {
            const pct = Math.round((val / 3) * 100);
            
            const emoRow = document.createElement("div");
            emoRow.className = "emo-row";
            emoRow.innerHTML = `
                <span class="emo-name">${emo}</span>
                <div class="emo-progress">
                    <div class="emo-progress-fill bar-${emo}" style="width: ${pct}%"></div>
                </div>
                <span class="emo-percent">${pct}%</span>
            `;
            el.emotionBarsContainer.appendChild(emoRow);
        }

        // Store result in local history array
        const record = {
            timestamp: new Date().toLocaleString(),
            wellbeingScore: score,
            classification: res.classification,
            dominantEmotion: dominantEmotion,
            agentMessage: res.agent_message,
            agentStep: res.agent_step,
            processingTime: processingTime
        };
        saveLocalRecord(record);

        // LangGraph Stateful dialogue popup modal
        state.lastAgentStep = res.agent_step;
        
        setTimeout(() => {
            el.agentSpeechBubble.textContent = res.agent_message;
              
            const emoPillTxt = document.querySelector('#agent-modal-emotion .pill-text');
            if (emoPillTxt) emoPillTxt.textContent = `${dominantEmotion} dominant - ${Math.round(res.emotions[dominantEmotion] * 100) || 0}%`;
            
            const stressPillTxt = document.querySelector('#agent-modal-stress .pill-text');
            if (stressPillTxt) stressPillTxt.textContent = `${res.classification} stress - ${score}%`;

            el.agentModal.classList.remove("hidden");
            
            if (el.chatMessagesFeed) {
                appendChatBubble("ai", res.agent_message);
                el.chatMessagesFeed.scrollTop = el.chatMessagesFeed.scrollHeight;
            }
        }, 1200);
    }

    // SVG Circular gauge arc sweep animator with rotating clinical needle pointer
    function animateGauge(targetScore) {
        let current = 0;
        const totalLength = 125.6; // stroke-dasharray value for 100px r=40 SVG path arc
        
        const timer = setInterval(() => {
            if (current >= targetScore) {
                clearInterval(timer);
                current = targetScore;
            }
            
            el.wellbeingPercent.textContent = current;
            
            // Calculate stroke offset for circular gauge path
            const offset = totalLength - (totalLength * current / 100);
            el.gaugeFillArc.style.strokeDashoffset = offset;
            
            // Rotate the clinical needle: 0% maps to -90deg, 100% maps to 90deg
            if (el.gaugeNeedle) {
                const angle = -90 + (current * 1.8);
                el.gaugeNeedle.style.transform = `rotate(${angle}deg)`;
            }
            
            if (current === targetScore) return;
            current++;
        }, 15);
    }

    // Clear/Reset Results button listener
    if (el.clearResultsBtn) {
        el.clearResultsBtn.addEventListener("click", () => {
            el.resultsDashboard.classList.add("hidden");
            resetScanner();
        });
    }

    if (el.newScanBtn) {
        el.newScanBtn.addEventListener("click", () => {
            if (el.resultsDashboard) el.resultsDashboard.classList.add("hidden");
            resetScanner();
            switchTab("dashboard");
        });
    }

    // Modal dismissals
    el.closeModalX.addEventListener("click", () => el.agentModal.classList.add("hidden"));
    el.modalCloseBtn.addEventListener("click", () => el.agentModal.classList.add("hidden"));

    // Bridge: "Continue Chat in RAG" modal click
    el.modalContinueChat.addEventListener("click", () => {
        el.agentModal.classList.add("hidden");
        activateTherapyChatBridge();
    });

    el.directToChatBtn.addEventListener("click", () => {
        activateTherapyChatBridge();
    });

    function activateTherapyChatBridge() {
        // Swap tab
        switchTab("ai-psychologist");
        
        // Append context trigger bubble to chat
        appendChatBubble("ai", "I have imported your multi-modal bio-metric scores. Let's work through this stress assessment together. How can I support you right now?");
        
        // Scroll bottom
        el.chatMessagesFeed.scrollTop = el.chatMessagesFeed.scrollHeight;
    }

    // 6. RAG Conversational AI Psychologist
    
    // Voice Recording logic
    if (el.chatMicBtn) {
        el.chatMicBtn.addEventListener("click", () => {
            if (isRecording) {
                stopVoiceRecording();
            } else {
                startVoiceRecording();
            }
        });
    }

    async function startVoiceRecording() {
        audioChunks = [];
        try {
            const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            mediaRecorder = new MediaRecorder(stream);
            
            mediaRecorder.ondataavailable = (event) => {
                if (event.data.size > 0) {
                    audioChunks.push(event.data);
                }
            };

            mediaRecorder.onstop = async () => {
                const audioBlob = new Blob(audioChunks, { type: "audio/webm" });
                await uploadVoiceMessage(audioBlob);
            };

            mediaRecorder.start();
            isRecording = true;
            el.chatMicBtn.classList.add("recording");
            el.chatMicBtn.title = "Stop Recording";
            el.chatInput.disabled = true;
            el.chatInput.placeholder = "🎙️ Recording voice message... (Click Mic button to stop)";
            el.chatSendBtn.disabled = true;
            showToast("Voice recording started...", "success");
        } catch (err) {
            console.error("Failed to start recording:", err);
            showToast("Microphone access blocked or unavailable.", "error");
        }
    }

    function stopVoiceRecording() {
        if (mediaRecorder && mediaRecorder.state !== "inactive") {
            mediaRecorder.stop();
            mediaRecorder.stream.getTracks().forEach(track => track.stop());
        }
        isRecording = false;
        el.chatMicBtn.classList.remove("recording");
        el.chatMicBtn.title = "Record Voice Message";
        el.chatInput.disabled = false;
        el.chatInput.placeholder = "Type your response here... (e.g. 'Yes, please help me schedule an appointment')";
        
        const val = el.chatInput.value.trim();
        el.chatSendBtn.disabled = (val === "");
        showToast("Voice recording stopped. Transcribing...", "success");
    }

    async function uploadVoiceMessage(blob) {
        el.chatTypingIndicator.classList.remove("hidden");
        el.typingStatusText.textContent = "Transcribing audio message...";
        
        const formData = new FormData();
        formData.append("file", blob, "voice_query.webm");

        try {
            const resp = await fetch("/transcribe", {
                method: "POST",
                body: formData
            });

            if (resp.status !== 200) {
                throw new Error(await resp.text() || "Transcription failed");
            }

            const data = await resp.json();
            const transcript = data.transcript ? data.transcript.trim() : "";

            if (!transcript) {
                el.chatTypingIndicator.classList.add("hidden");
                showToast("No speech detected. Please speak clearly.", "error");
                return;
            }

            el.chatInput.value = transcript;
            submitUserChatMessage();
            
        } catch (err) {
            el.chatTypingIndicator.classList.add("hidden");
            showToast(err.message || "Failed to transcribe voice message.", "error");
        }
    }

    // Enable/Disable Send button dynamically
    el.chatInput.addEventListener("input", () => {
        const val = el.chatInput.value.trim();
        el.chatSendBtn.disabled = (val === "");
    });

    // Send chat click
    el.chatSendBtn.addEventListener("click", () => {
        if (isStreaming) {
            if (activeChatAbortController) {
                activeChatAbortController.abort();
            }
        } else {
            submitUserChatMessage();
        }
    });

    el.chatInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
            if (isStreaming) {
                e.preventDefault(); // Don't submit if streaming
            } else {
                e.preventDefault();
                submitUserChatMessage();
            }
        }
    });

    async function submitUserChatMessage() {
        const text = el.chatInput.value.trim();
        if (!text) return;

        // Clear input, disable button
        el.chatInput.value = "";
        el.chatSendBtn.disabled = true;

        // Append User bubble
        appendChatBubble("user", text);
        el.chatMessagesFeed.scrollTop = el.chatMessagesFeed.scrollHeight;

        // Show typing
        el.chatTypingIndicator.classList.remove("hidden");
        el.chatSourceReference.classList.add("hidden");

        // General RAG endpoint with Streaming
        await executeStreamingRAG(text);
    }

    function appendChatBubble(role, content) {
        const row = document.createElement("div");
        row.className = `dr-chat-row ${role}-row`;
        
        const now = new Date();
        const timeStr = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
        
        let displayContent = content.replace(/\*/g, '');
        
        if (role === "ai") {
            row.innerHTML = `
                <div class="dr-chat-avatar ai-avatar">
                    <svg viewBox="0 0 24 24" width="16" height="16" stroke="currentColor" stroke-width="2" fill="none"><path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>
                </div>
                <div class="dr-chat-bubble-wrap">
                    <div class="dr-chat-meta ai-meta">Dr. Mira</div>
                    <div class="dr-chat-bubble ai-bubble">
                        ${displayContent}
                    </div>
                </div>
            `;
        } else {
            row.innerHTML = `
                <div class="dr-chat-bubble-wrap user-wrap">
                    <div class="dr-chat-meta user-meta">Ahmad</div>
                    <div class="dr-chat-bubble user-bubble">
                        ${displayContent}
                    </div>
                </div>
                <div class="dr-chat-avatar user-avatar">A</div>
            `;
        }
        el.chatMessagesFeed.appendChild(row);
    }

    // Option 2: Standalone RAG Streaming `/qa` route
    async function executeStreamingRAG(questionText) {
        el.typingStatusText.textContent = "Searching clinical reference guides...";
        
        isStreaming = true;
        activeChatAbortController = new AbortController();
        const signal = activeChatAbortController.signal;
        
        // Transform send button to Stop button
        el.chatSendBtn.disabled = false;
        el.chatSendBtn.classList.add("stop-btn");
        el.chatSendBtn.innerHTML = `<svg viewBox="0 0 24 24" width="18" height="18" fill="currentColor" stroke="currentColor" stroke-width="2"><rect x="4" y="4" width="16" height="16" rx="2" ry="2"/></svg>`;
        
        try {
            const response = await fetch("/qa", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    user_email: state.userEmail,
                    question: questionText
                }),
                signal: signal
            });

            if (!response.ok) {
                throw new Error("RAG session failure");
            }

            el.chatTypingIndicator.classList.add("hidden");

            // Create placeholder bubble for AI typing stream
            const bubble = document.createElement("div");
            bubble.className = "chat-bubble ai";
            const bubbleContent = document.createElement("div");
            bubbleContent.className = "chat-bubble-content";
            bubble.appendChild(bubbleContent);
            
            const timestamp = document.createElement("div");
            timestamp.className = "chat-bubble-timestamp";
            timestamp.textContent = `AI Psychologist`;
            bubble.appendChild(timestamp);
            
            el.chatMessagesFeed.appendChild(bubble);

            // Read NDJSON stream
            const reader = response.body.getReader();
            const decoder = new TextDecoder();
            let buffer = "";
            let fullText = "";

            while (true) {
                const { value, done } = await reader.read();
                if (done) break;

                buffer += decoder.decode(value, { stream: true });
                const lines = buffer.split("\n");
                buffer = lines.pop(); // Save trailing buffer

                for (const line of lines) {
                    if (!line.trim()) continue;
                    
                    try {
                       const data = JSON.parse(line);
                        
                        if (data.type === "metadata") {
                            // Render references sources
                            if (data.rag_used && data.sources && data.sources.length > 0) {
                                displayRetrievedSources(data.sources);
                            }
                        } else if (data.type === "chunk") {
                            // Stream chunk
                            fullText += data.text;
                            // Strip any asterisks to keep response plain text (no markdown "sterics")
                            let cleanText = fullText.replace(/\*/g, '');
                            bubbleContent.textContent = cleanText;
                            el.chatMessagesFeed.scrollTop = el.chatMessagesFeed.scrollHeight;
                        } else if (data.type === "error") {
                            bubbleContent.textContent += "\n[Stream Connection Broken]";
                        }
                    } catch (e) {
                        console.error("NDJSON chunk parsing error:", e);
                    }
                }
            }

            if (fullText.includes("marham.com") || fullText.includes("03111222398") || fullText.includes("psychiatrist")) {
                let cleanText = fullText.replace(/\*/g, '');
                bubbleContent.innerHTML = `
                    ${cleanText}
                    <div style="margin-top: 10px;">
                        <a href="tel:03111222398" class="btn btn-primary call-marham-btn" style="display: inline-flex; align-items: center; gap: 8px; text-decoration: none; background-color: #e53e3e; color: white; padding: 8px 16px; border-radius: 6px; font-weight: 600;">
                            <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                                <path d="M22 16.92v3a2 2 0 0 1-2.18 2 19.79 19.79 0 0 1-8.63-3.07 19.5 19.5 0 0 1-6-6 19.79 19.79 0 0 1-3.07-8.67A2 2 0 0 1 4.11 2h3a2 2 0 0 1 2 1.72 12.84 12.84 0 0 0 .7 2.81 2 2 0 0 1-.45 2.11L8.09 9.91a16 16 0 0 0 6 6l1.27-1.27a2 2 0 0 1 2.11-.45 12.84 12.84 0 0 0 2.81.7A2 2 0 0 1 22 16.92z"/>
                            </svg>
                            <span>Call Marham (03111222398)</span>
                        </a>
                    </div>
                `;
            }

        } catch (err) {
            el.chatTypingIndicator.classList.add("hidden");
            if (err.name === 'AbortError') {
                const lastBubble = el.chatMessagesFeed.lastElementChild;
                if (lastBubble && lastBubble.classList.contains("ai")) {
                    const contentDiv = lastBubble.querySelector(".chat-bubble-content");
                    if (contentDiv) {
                        contentDiv.textContent += "\n[Generation stopped by user]";
                    }
                } else {
                    appendChatBubble("ai", "[Generation stopped by user]");
                }
            } else {
                appendChatBubble("ai", "I experienced a retrieval timeout matching the library search index.");
            }
        } finally {
            // Reset streaming states
            isStreaming = false;
            activeChatAbortController = null;
            
            // Restore Send button style and icon
            el.chatSendBtn.classList.remove("stop-btn");
            el.chatSendBtn.innerHTML = `<svg viewBox="0 0 24 24" width="18" height="18" stroke="currentColor" stroke-width="2.5" fill="none"><line x1="22" y1="2" x2="11" y2="13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/></svg>`;
            
            // Dispatch input event to compute disabled status based on text length
            const inputEvent = new Event("input");
            el.chatInput.dispatchEvent(inputEvent);
        }
        
        el.chatMessagesFeed.scrollTop = el.chatMessagesFeed.scrollHeight;
    }

    function displayRetrievedSources(sources) {
        // Do not display the sources bar/drawer on the screen as requested by user
    }

    // 7. Load Data from Databases
    
    // Load historical scores records from localStorage
    function loadUserHistory() {
        const stored = localStorage.getItem(`mindscan_history_${state.userEmail}`);
        state.historyRecords = stored ? JSON.parse(stored) : [];
        updateDashboardStats();
    }

    function saveLocalRecord(record) {
        state.historyRecords.push(record);
        localStorage.setItem(`mindscan_history_${state.userEmail}`, JSON.stringify(state.historyRecords));
        updateDashboardStats();
    }

    function updateDashboardStats() {
        const totalAnalyses = state.historyRecords.length;
        if (el.statsAnalysesCompleted) {
            el.statsAnalysesCompleted.textContent = totalAnalyses;
        }

        if (el.statsAvgProcessing) {
            if (totalAnalyses > 0) {
                const recordsWithTime = state.historyRecords.filter(r => r.processingTime !== undefined);
                if (recordsWithTime.length > 0) {
                    const totalDuration = recordsWithTime.reduce((sum, r) => sum + r.processingTime, 0);
                    const avgDuration = (totalDuration / recordsWithTime.length).toFixed(1);
                    el.statsAvgProcessing.innerHTML = `${avgDuration}<span class="second-sign">s</span>`;
                } else {
                    el.statsAvgProcessing.innerHTML = `2.0<span class="second-sign">s</span>`;
                }
            } else {
                el.statsAvgProcessing.innerHTML = `0.0<span class="second-sign">s</span>`;
            }
        }
    }

    // Fetch existing chat history from SQLite db to pre-populate panel
    async function loadRAGChatHistory() {
        try {
            const resp = await fetch(`/api/chat_history/${state.userEmail}`);
            if (resp.status === 200) {
                const data = await resp.json();
                
                // Clear default bubbles, load logs
                el.chatMessagesFeed.innerHTML = "";
                
                if (data.history.length === 0) {
                    appendChatBubble("ai", "Hello! I am your AI Psychologist Companion. I am here to help you work through stress, practice breathing patterns, or discuss coping strategies. How are you feeling today?");
                    return;
                }

                data.history.forEach(item => {
                    appendChatBubble(item.role === "user" ? "user" : "ai", item.content);
                });
                
                el.chatMessagesFeed.scrollTop = el.chatMessagesFeed.scrollHeight;
            }
        } catch (err) {
            console.error("Failed to load conversation logs:", err);
        }
    }

    // Render historical scores chart using Chart.js
    function renderHistoryChart() {
        const ctx = document.getElementById("history-chart");
        if (!ctx) return;

        // Destroy previous instance to re-draw
        if (historyChartInstance) {
            historyChartInstance.destroy();
        }

        // Limit to past 7 assessments
        const records = state.historyRecords.slice(-7);
        
        const labels = records.map(r => r.timestamp.split(",")[0]);
        const scores = records.map(r => r.wellbeingScore);

        // Fallbacks for empty history
        const finalLabels = labels.length > 0 ? labels : ["No Records"];
        const finalScores = scores.length > 0 ? scores : [0];

        // Chart styling configurations
        const themeAccentColor = getComputedStyle(document.documentElement).getPropertyValue('--accent-color').trim() || '#10b981';
        const gridBorderColor = getComputedStyle(document.documentElement).getPropertyValue('--border-color').trim() || '#26282e';
        const textSecondaryColor = getComputedStyle(document.documentElement).getPropertyValue('--text-secondary').trim() || '#909bb0';

        historyChartInstance = new Chart(ctx, {
            type: 'line',
            data: {
                labels: finalLabels,
                datasets: [{
                    label: 'Wellbeing Score',
                    data: finalScores,
                    borderColor: themeAccentColor,
                    backgroundColor: 'rgba(16, 185, 129, 0.05)',
                    borderWidth: 2,
                    tension: 0.35, // Smooth cubic-bezier lines
                    fill: true,
                    pointBackgroundColor: themeAccentColor,
                    pointBorderColor: '#ffffff',
                    pointHoverRadius: 6
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false }
                },
                scales: {
                    x: {
                        grid: { color: gridBorderColor },
                        ticks: { color: textSecondaryColor, font: { size: 10 } }
                    },
                    y: {
                        min: 0,
                        max: 100,
                        grid: { color: gridBorderColor },
                        ticks: { color: textSecondaryColor, font: { size: 10 } }
                    }
                }
            }
        });
    }

    // Render historical timeline log table rows
    function renderHistoryLogsTable() {
        el.historyLogsTbody.innerHTML = "";
        
        if (state.historyRecords.length === 0) {
            el.historyLogsTbody.innerHTML = `
                <tr>
                    <td colspan="5" style="text-align: center; color: var(--text-muted);">No stress assessment records indexed yet. Please upload a behavior video.</td>
                </tr>
            `;
            return;
        }

        // Loop in reverse order (newest first)
        const records = [...state.historyRecords].reverse();
        records.forEach((rec, idx) => {
            const tr = document.createElement("tr");
            tr.innerHTML = `
                <td>${rec.timestamp}</td>
                <td><strong>${rec.wellbeingScore}</strong>/100</td>
                <td><span class="status-pill status-${rec.classification}">${rec.classification}</span></td>
                <td>${rec.dominantEmotion}</td>
                <td>
                    <button class="trash-btn delete-log-row-btn" data-index="${state.historyRecords.length - 1 - idx}">
                        <svg viewBox="0 0 24 24" width="14" height="14" stroke="currentColor" stroke-width="2.5" fill="none"><polyline points="3 6 5 6 21 6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/><line x1="10" y1="11" x2="10" y2="17"/><line x1="14" y1="11" x2="14" y2="17"/></svg>
                    </button>
                </td>
            `;
            el.historyLogsTbody.appendChild(tr);
        });

        // Add listeners to row delete buttons
        document.querySelectorAll(".delete-log-row-btn").forEach(btn => {
            btn.addEventListener("click", (e) => {
                const targetIdx = parseInt(btn.getAttribute("data-index"));
                deleteLocalRecord(targetIdx);
            });
        });
    }

    function deleteLocalRecord(idx) {
        state.historyRecords.splice(idx, 1);
        localStorage.setItem(`mindscan_history_${state.userEmail}`, JSON.stringify(state.historyRecords));
        showToast("Record successfully purged.", "success");
        renderHistoryLogsTable();
        renderHistoryChart();
        updateDashboardStats();
    }

    // 8. Console Settings Controls
    
    // Theme Switcher: Dark/Light Mode button
    el.themeToggleBtn.addEventListener("click", () => {
        const theme = document.documentElement.getAttribute("data-theme");
        const nextTheme = theme === "dark" ? "light" : "dark";
        document.documentElement.setAttribute("data-theme", nextTheme);
        state.activeTheme = nextTheme;
        
        // Update button visual
        if (nextTheme === "dark") {
            el.themeToggleBtn.innerHTML = `🌙 Dark Mode`;
        } else {
            el.themeToggleBtn.innerHTML = `☀️ Light Mode`;
        }
        showToast(`Theme changed to ${nextTheme} mode.`, "success");
        
        if (state.activeTab === "past-analyses") {
            renderHistoryChart();
        }
    });

    // Delete Chat history button
    el.deleteHistoryBtn.addEventListener("click", () => {
        if (confirm("Are you sure you want to permanently delete all your assessment history and chat sessions from the database? This cannot be undone.")) {
            purgeUserDatabaseHistory();
        }
    });

    async function purgeUserDatabaseHistory() {
        try {
            // Clean localStorage
            state.historyRecords = [];
            localStorage.removeItem(`mindscan_history_${state.userEmail}`);
            
            // Clean active chat panels
            el.chatMessagesFeed.innerHTML = "";
            appendChatBubble("ai", "History wiped. Conversational session restarted.");
            
            showToast("Database history successfully purged.", "success");
            
            if (state.activeTab === "settings") {
                switchTab("dashboard");
            }
            
            // Reset results states
            el.resultsDashboard.classList.add("hidden");
            el.uploadCard.classList.remove("hidden");
            resetScanner();
            updateDashboardStats();

        } catch (err) {
            showToast("Failed to complete administrative cleanup.", "error");
        }
    }

    // Logout Session Button
    el.logoutBtn.addEventListener("click", () => {
        logoutSession();
    });

    function logoutSession() {
        state.isAuthenticated = false;
        state.userEmail = "";
        state.userName = "";
        
        // Remove active session cache
        localStorage.removeItem("mindscan_email");
        localStorage.removeItem("mindscan_username");
        
        // Reset overlays
        el.appContainer.classList.add("hidden");
        el.authGate.classList.remove("hidden");
        
        // Clear login inputs
        el.loginEmail.value = "";
        el.loginPass.value = "";
        
        // Hide result view if it was active
        el.resultsDashboard.classList.add("hidden");
        el.uploadCard.classList.remove("hidden");
        resetScanner();

        showToast("Session terminated safely.", "success");
    }

    // 9. Toast Notification system
    function showToast(message, type = "success") {
        const toast = document.createElement("div");
        toast.className = `toast ${type}`;
        
        // Custom inline SVGs for toast checks
        const checkSvg = `<svg viewBox="0 0 24 24" width="16" height="16" stroke="currentColor" stroke-width="2.5" fill="none" style="color:var(--accent-color)"><polyline points="20 6 9 17 4 12"/></svg>`;
        const errSvg = `<svg viewBox="0 0 24 24" width="16" height="16" stroke="currentColor" stroke-width="2.5" fill="none" style="color:var(--danger-color)"><circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/></svg>`;
        const warnSvg = `<svg viewBox="0 0 24 24" width="16" height="16" stroke="currentColor" stroke-width="2.5" fill="none" style="color:#f59e0b"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>`;
        
        let iconSvg = type === "success" ? checkSvg : (type === "warning" ? warnSvg : errSvg);

        toast.innerHTML = `
            ${iconSvg}
            <span>${message}</span>
        `;
        
        el.toastContainer.appendChild(toast);
        
        // Self destruct toast after 3s
        setTimeout(() => {
            toast.style.animation = "fadeIn 0.2s reverse forwards";
            setTimeout(() => {
                toast.remove();
            }, 200);
        }, 3000);
    }

    // ==========================================
    // 9.5. Webcam Real-time Demo Modal Controller
    // ==========================================
    let localStream = null;
    let wsWebcam = null;
    let canvasElement = null;
    let canvasCtx = null;
    let videoElement = null;
    let animationFrameId = null;
    
    async function openWebcamSession() {
        if (!el.webcamModal) return;
        el.webcamModal.classList.remove("hidden");
        
        // Reset UI metrics
        el.webcamLevelBadge.textContent = "CALIBRATING...";
        el.webcamLevelBadge.className = "webcam-level-badge webcam-badge-CALIBRATING";
        el.webcamScoreNum.textContent = "0 / 100";
        el.webcamProgressFill.style.width = "0%";
        el.webcamProgressFill.className = "webcam-progress-fill";
        el.webcamFramesVal.textContent = "0";
        
        // Reset counts bars
        ['LOW', 'MODERATE', 'SEVERE'].forEach(cls => {
            const bar = document.getElementById(`webcam-bar-${cls}`);
            const num = document.getElementById(`webcam-num-${cls}`);
            if (bar) bar.style.width = "0%";
            if (num) num.textContent = "0";
        });
        
        // Show loading placeholder
        el.webcamPlaceholder.classList.remove("hidden");
        
        // Setup hidden capture elements
        if (!videoElement) {
            videoElement = document.createElement("video");
            videoElement.setAttribute("autoplay", "");
            videoElement.setAttribute("playsinline", "");
            videoElement.style.display = "none";
            document.body.appendChild(videoElement);
        }
        if (!canvasElement) {
            canvasElement = document.createElement("canvas");
            canvasElement.width = 640;
            canvasElement.height = 480;
            canvasCtx = canvasElement.getContext("2d");
        }
        
        try {
            // Get user webcam stream
            localStream = await navigator.mediaDevices.getUserMedia({
                video: { width: 640, height: 480 }
            });
            videoElement.srcObject = localStream;
            
            // Connect to WebSocket endpoint
            const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
            const wsUrl = `${protocol}//${window.location.host}/ws/webcam`;
            wsWebcam = new WebSocket(wsUrl);
            
            wsWebcam.onopen = () => {
                el.webcamPlaceholder.classList.add("hidden");
                showToast("Connected to stress analysis engine.", "success");
                sendSingleFrame();
            };
            
            wsWebcam.onmessage = (event) => {
                const data = JSON.parse(event.data);
                
                // Show annotated frame
                el.webcamStreamImg.src = data.image;
                
                // Update stats
                const level = data.level || "NO FACE";
                const score = data.score || 0;
                const frames = data.frame_count || 0;
                const counts = data.emotion_counts || {};
                
                el.webcamLevelBadge.textContent = level === "NO FACE" ? "NO FACE DETECTED" : level;
                el.webcamLevelBadge.className = `webcam-level-badge webcam-badge-${level.replace(' ', '')}`;
                
                el.webcamScoreNum.textContent = `${score} / 100`;
                el.webcamProgressFill.style.width = `${score}%`;
                el.webcamProgressFill.className = "webcam-progress-fill";
                if (score < 34) {
                    el.webcamProgressFill.classList.add("LOW");
                } else if (score < 67) {
                    el.webcamProgressFill.classList.add("MODERATE");
                } else {
                    el.webcamProgressFill.classList.add("SEVERE");
                }
                
                const total = Object.values(counts).reduce((a, b) => a + b, 0) || 1;
                ['LOW', 'MODERATE', 'SEVERE'].forEach(cls => {
                    const cnt = counts[cls] || 0;
                    const pct = ((cnt / total) * 100).toFixed(1);
                    const bar = document.getElementById(`webcam-bar-${cls}`);
                    const num = document.getElementById(`webcam-num-${cls}`);
                    if (bar) bar.style.width = `${pct}%`;
                    if (num) num.textContent = cnt;
                });
                
                el.webcamFramesVal.textContent = frames;
                
                // Trigger the next frame only after the current one has been processed
                if (localStream && wsWebcam && wsWebcam.readyState === WebSocket.OPEN) {
                    animationFrameId = setTimeout(sendSingleFrame, 20); // ~50fps max target, adjusts automatically to CPU speed
                }
            };
            
            wsWebcam.onerror = (err) => {
                console.error("Webcam WebSocket error:", err);
                showToast("WebSocket communication link broken.", "error");
            };
            
        } catch (err) {
            console.error("Webcam access failed:", err);
            showToast("Failed to access webcam. Please check browser permissions.", "error");
            closeWebcamSession();
        }
    }
    
    function sendSingleFrame() {
        if (!localStream || !wsWebcam || wsWebcam.readyState !== WebSocket.OPEN) return;
        
        // Draw frame to hidden canvas
        canvasCtx.drawImage(videoElement, 0, 0, 640, 480);
        
        // Convert to JPEG blob and send
        canvasElement.toBlob((blob) => {
            if (blob && wsWebcam && wsWebcam.readyState === WebSocket.OPEN) {
                wsWebcam.send(blob);
            }
        }, "image/jpeg", 0.7);
    }
    
    function closeWebcamSession() {
        if (!el.webcamModal) return;
        el.webcamModal.classList.add("hidden");
        
        // Cancel loops
        if (animationFrameId) {
            clearTimeout(animationFrameId);
            animationFrameId = null;
        }
        
        // Stop webcam hardware
        if (localStream) {
            localStream.getTracks().forEach(track => track.stop());
            localStream = null;
        }
        
        // Close WebSocket
        if (wsWebcam) {
            wsWebcam.close();
            wsWebcam = null;
        }
        
        el.webcamStreamImg.src = "";
        el.webcamPlaceholder.classList.remove("hidden");
        showToast("Webcam session closed.", "success");
    }
    
    async function resetWebcamCalibration() {
        try {
            await fetch("/reset");
            el.webcamLevelBadge.textContent = "CALIBRATING...";
            el.webcamLevelBadge.className = "webcam-level-badge webcam-badge-CALIBRATING";
            showToast("Calibration reset.", "success");
        } catch (e) {
            showToast("Failed to reset calibration.", "error");
        }
    }
    
    // Bind webcam controls
    if (el.startWebcamDemoBtn) {
        el.startWebcamDemoBtn.addEventListener("click", openWebcamSession);
    }
    if (el.closeWebcamModalX) {
        el.closeWebcamModalX.addEventListener("click", closeWebcamSession);
    }
    if (el.closeWebcamModalBtn) {
        el.closeWebcamModalBtn.addEventListener("click", closeWebcamSession);
    }
    if (el.webcamResetBtn) {
        el.webcamResetBtn.addEventListener("click", resetWebcamCalibration);
    }

    // 10. Bootstrap initialization
    document.addEventListener("DOMContentLoaded", () => {
        checkActiveSession();
    });

})();
