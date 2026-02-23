/**
 * app.js - Shared client-side JavaScript for Program Risk AI web UI.
 *
 * Responsibilities:
 *   - API health check on every page load (updates navbar status indicator)
 *   - Shared utility functions used across templates
 *
 * All page-specific logic lives in the {% block scripts %} of each template
 * to keep this file minimal and cacheable.
 */

(function () {
    "use strict";

    var API_BASE = "http://localhost:8000";

    /**
     * Check API health and update the navbar status indicator.
     * Called automatically on DOMContentLoaded.
     */
    function checkApiHealth() {
        var dot = document.getElementById("api-status-indicator");
        var text = document.getElementById("api-status-text");
        if (!dot || !text) return;

        fetch(API_BASE + "/health", { method: "GET", cache: "no-cache" })
            .then(function (response) {
                if (!response.ok) throw new Error("non-ok status");
                return response.json();
            })
            .then(function (data) {
                dot.className = "status-dot status-ok";
                text.textContent = data.model_loaded ? "API + Model Ready" : "API Online (no model)";
            })
            .catch(function () {
                dot.className = "status-dot status-error";
                text.textContent = "API Offline";
            });
    }

    /**
     * Format a number to a fixed number of decimal places.
     * Returns "--" for null/undefined/NaN.
     */
    window.PRA = {
        formatNum: function (val, decimals) {
            if (val === null || val === undefined || isNaN(val)) return "--";
            return Number(val).toFixed(decimals !== undefined ? decimals : 2);
        },

        /**
         * Convert a risk level string to a CSS badge class.
         */
        riskBadgeClass: function (level) {
            var map = {
                "LOW": "badge-success",
                "MEDIUM": "badge-warning",
                "HIGH": "badge-danger",
                "CRITICAL": "badge-critical",
            };
            return map[level] || "badge-secondary";
        },

        /**
         * Show a temporary toast-style notification.
         * Creates and removes a DOM element automatically.
         */
        toast: function (message, type) {
            var el = document.createElement("div");
            el.className = "flash-message flash-" + (type || "info");
            el.textContent = message;
            el.style.cssText = "position:fixed;top:70px;right:1.5rem;z-index:9999;max-width:360px;box-shadow:0 4px 12px rgba(0,0,0,0.15);";
            document.body.appendChild(el);
            setTimeout(function () {
                el.style.opacity = "0";
                el.style.transition = "opacity 0.4s";
                setTimeout(function () { el.remove(); }, 400);
            }, 3500);
        },
    };

    document.addEventListener("DOMContentLoaded", function () {
        checkApiHealth();
    });
})();
