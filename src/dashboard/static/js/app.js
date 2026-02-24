/**
 * Smart Vision Analytics Platform – Dashboard Client
 * ====================================================
 * Polls the REST API and updates the monitoring dashboard
 * with live camera feeds, KPIs, detection stats, and alerts.
 */

(() => {
    "use strict";

    // ---- Configuration ----
    const API_BASE     = "";          // same origin
    const POLL_MS      = 2000;        // status / metrics polling interval
    const ALERT_POLL   = 3000;        // alert polling interval
    const MAX_ALERTS   = 50;

    // ---- DOM references ----
    const $id = (id) => document.getElementById(id);
    const dom = {
        status:       $id("system-status"),
        cameras:      $id("kpi-cameras"),
        detections:   $id("kpi-detections"),
        fps:          $id("kpi-fps"),
        alerts:       $id("kpi-alerts"),
        cameraGrid:   $id("camera-grid"),
        detChart:     $id("detection-chart"),
        alertFeed:    $id("alert-feed"),
        moduleList:   $id("module-list"),
        btnTheme:     $id("btn-theme"),
        btnGrid2:     $id("btn-grid-2"),
        btnGrid3:     $id("btn-grid-3"),
    };

    // ---- State ----
    let knownCameras = {};   // id -> { name, status }

    // ---- Theme toggle ----
    const storedTheme = localStorage.getItem("svap-theme") || "dark";
    if (storedTheme === "light") document.documentElement.setAttribute("data-theme", "light");

    dom.btnTheme.addEventListener("click", () => {
        const current = document.documentElement.getAttribute("data-theme");
        const next = current === "light" ? "" : "light";
        document.documentElement.setAttribute("data-theme", next);
        localStorage.setItem("svap-theme", next || "dark");
        dom.btnTheme.querySelector("i").className = next ? "fas fa-sun" : "fas fa-moon";
    });

    // ---- Grid layout toggle ----
    dom.btnGrid2.addEventListener("click", () => setGrid(2));
    dom.btnGrid3.addEventListener("click", () => setGrid(3));

    function setGrid(cols) {
        dom.cameraGrid.className = `camera-grid cols-${cols}`;
        dom.btnGrid2.classList.toggle("active", cols === 2);
        dom.btnGrid3.classList.toggle("active", cols === 3);
    }

    // ---- API helpers ----
    async function api(path) {
        try {
            const res = await fetch(`${API_BASE}/api/v1${path}`);
            if (!res.ok) throw new Error(res.statusText);
            return await res.json();
        } catch (e) {
            console.warn(`API ${path}:`, e.message);
            return null;
        }
    }

    // ---- Status polling ----
    async function pollStatus() {
        const data = await api("/status");
        if (!data) {
            dom.status.className = "status-badge offline";
            dom.status.innerHTML = '<i class="fas fa-circle"></i> Offline';
            return;
        }
        dom.status.className = "status-badge online";
        dom.status.innerHTML = '<i class="fas fa-circle"></i> Online';
        dom.cameras.textContent = data.active_cameras || 0;
    }

    // ---- Camera feeds ----
    async function pollCameras() {
        const data = await api("/cameras");
        if (!data || !data.cameras) return;

        const cameras = data.cameras;
        dom.cameras.textContent = cameras.filter(c => c.status === "active").length;

        // Rebuild camera grid if camera list changed
        const ids = cameras.map(c => c.camera_id).sort().join(",");
        const knownIds = Object.keys(knownCameras).sort().join(",");

        if (ids !== knownIds) {
            rebuildCameraGrid(cameras);
        }

        // Update per-camera info
        cameras.forEach(cam => {
            knownCameras[cam.camera_id] = cam;
        });
    }

    function rebuildCameraGrid(cameras) {
        if (cameras.length === 0) {
            dom.cameraGrid.innerHTML = `
                <div class="camera-card placeholder">
                    <div class="camera-placeholder">
                        <i class="fas fa-video-slash"></i>
                        <p>No cameras connected</p>
                    </div>
                </div>`;
            knownCameras = {};
            return;
        }

        dom.cameraGrid.innerHTML = "";
        knownCameras = {};

        cameras.forEach(cam => {
            knownCameras[cam.camera_id] = cam;
            const card = document.createElement("div");
            card.className = "camera-card";
            card.id = `cam-${cam.camera_id}`;
            card.innerHTML = `
                <img src="/api/v1/cameras/${cam.camera_id}/feed" alt="${cam.name || cam.camera_id}" />
                <div class="camera-overlay">
                    <span class="cam-name">${cam.name || cam.camera_id}</span>
                    <span class="cam-fps" id="fps-${cam.camera_id}">-- fps</span>
                </div>`;
            dom.cameraGrid.appendChild(card);
        });
    }

    // ---- Metrics polling ----
    async function pollMetrics() {
        const cameraIds = Object.keys(knownCameras);
        if (cameraIds.length === 0) {
            dom.fps.textContent = "0";
            dom.detections.textContent = "0";
            return;
        }

        let totalFps = 0;
        let totalDets = 0;
        let count = 0;

        for (const cid of cameraIds) {
            const m = await api(`/metrics/${cid}`);
            if (!m) continue;
            const fps = m.fps || 0;
            totalFps += fps;
            totalDets += m.total_detections || 0;
            count++;

            const fpsEl = document.getElementById(`fps-${cid}`);
            if (fpsEl) fpsEl.textContent = `${fps.toFixed(1)} fps`;
        }

        dom.fps.textContent = count > 0 ? (totalFps / count).toFixed(1) : "0";
        dom.detections.textContent = totalDets;
    }

    // ---- Detection chart (horizontal bar) ----
    async function pollDetections() {
        const cameraIds = Object.keys(knownCameras);
        if (cameraIds.length === 0) return;

        // Aggregate class counts across cameras
        const classCounts = {};
        for (const cid of cameraIds) {
            const d = await api(`/detections/${cid}`);
            if (!d || !d.detections) continue;
            d.detections.forEach(det => {
                classCounts[det.class_name] = (classCounts[det.class_name] || 0) + 1;
            });
        }

        const entries = Object.entries(classCounts)
            .sort((a, b) => b[1] - a[1])
            .slice(0, 8);

        if (entries.length === 0) {
            dom.detChart.innerHTML = '<div class="chart-placeholder">No detections yet</div>';
            return;
        }

        const max = entries[0][1] || 1;
        dom.detChart.innerHTML = entries
            .map(([cls, cnt]) => `
                <div class="det-bar-row">
                    <span class="det-bar-label">${cls}</span>
                    <div class="det-bar-track">
                        <div class="det-bar-fill" style="width:${(cnt / max * 100).toFixed(0)}%"></div>
                    </div>
                    <span class="det-bar-val">${cnt}</span>
                </div>`)
            .join("");
    }

    // ---- Alert feed ----
    async function pollAlerts() {
        const data = await api(`/alerts?limit=${MAX_ALERTS}`);
        if (!data || !data.alerts || data.alerts.length === 0) {
            dom.alertFeed.innerHTML = `
                <div class="alert-empty">
                    <i class="fas fa-check-circle"></i>
                    <p>No recent alerts</p>
                </div>`;
            dom.alerts.textContent = "0";
            return;
        }

        dom.alerts.textContent = data.alerts.length;

        dom.alertFeed.innerHTML = data.alerts
            .slice(0, 20)
            .map(a => {
                const sev = a.severity === "critical" ? "critical" :
                            a.severity === "warning" ? "warning" : "info";
                const icon = sev === "critical" ? "exclamation-circle" :
                             sev === "warning"  ? "exclamation-triangle" : "info-circle";
                const time = new Date(a.timestamp).toLocaleTimeString();
                return `
                    <div class="alert-item">
                        <i class="fas fa-${icon} alert-icon ${sev}"></i>
                        <div class="alert-body">
                            <div class="alert-msg">${escapeHtml(a.message || a.alert_type)}</div>
                            <div class="alert-time">${time} &middot; ${a.camera_id || ""}</div>
                        </div>
                    </div>`;
            })
            .join("");
    }

    // ---- Module health ----
    async function updateModuleStatus() {
        const data = await api("/status");
        if (!data || !data.modules) return;

        const items = dom.moduleList.querySelectorAll("li");
        const moduleNames = [
            "object_detection", "tracking", "segmentation",
            "face_analysis", "pose_estimation", "ocr", "anomaly_detection"
        ];

        items.forEach((li, idx) => {
            const dot = li.querySelector(".dot");
            const mod = data.modules?.[moduleNames[idx]];
            if (!mod) return;
            dot.className = "dot " + (
                mod.status === "active"  ? "dot-active" :
                mod.status === "error"   ? "dot-error"  :
                mod.status === "loading" ? "dot-loading" : "dot-idle"
            );
        });
    }

    // ---- Utilities ----
    function escapeHtml(str) {
        const el = document.createElement("span");
        el.textContent = str;
        return el.innerHTML;
    }

    // ---- Main polling loops ----
    async function tick() {
        await Promise.all([pollStatus(), pollCameras()]);
        await Promise.all([pollMetrics(), pollDetections(), updateModuleStatus()]);
    }

    async function alertTick() {
        await pollAlerts();
    }

    // Initial load
    tick();
    alertTick();

    // Intervals
    setInterval(tick, POLL_MS);
    setInterval(alertTick, ALERT_POLL);

})();
