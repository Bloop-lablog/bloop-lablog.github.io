(() => {
  const CONFIG = Object.assign(
    {
      // Replace with your real IDs once created:
      // ga4MeasurementId: "G-XXXXXXXXXX"
      // clarityProjectId: "YOUR_CLARITY_PROJECT_ID"
      ga4MeasurementId: "",
      clarityProjectId: ""
    },
    window.BLOOP_ANALYTICS_CONFIG || {}
  );

  const CONSENT_KEY = "bloop_analytics_consent";
  const isDebug = new URLSearchParams(location.search).get("debug_analytics") === "1";

  const copyByLang = {
    en: {
      title: "Privacy & Analytics",
      body: "We use optional analytics (Google Analytics 4 and Microsoft Clarity) to understand reading progress and improve articles. You can accept or decline anytime.",
      accept: "Accept",
      decline: "Decline",
      manage: "Cookie settings"
    },
    zh: {
      title: "隐私与统计",
      body: "本站使用可选的访问分析（Google Analytics 4 与 Microsoft Clarity）来了解阅读进度并改进内容。你可以随时接受或拒绝。",
      accept: "接受",
      decline: "拒绝",
      manage: "隐私设置"
    }
  };

  function getLang() {
    const lang = document.documentElement.lang || "en";
    return lang.toLowerCase().startsWith("zh") ? "zh" : "en";
  }

  function isLikelyEEARegion() {
    try {
      const tz = Intl.DateTimeFormat().resolvedOptions().timeZone || "";
      return tz.startsWith("Europe/") || tz === "Atlantic/Reykjavik" || tz === "Atlantic/Canary";
    } catch {
      return true;
    }
  }

  function getConsent() {
    try {
      return localStorage.getItem(CONSENT_KEY);
    } catch {
      return null;
    }
  }

  function setConsent(value) {
    try {
      localStorage.setItem(CONSENT_KEY, value);
    } catch {}
  }

  window.dataLayer = window.dataLayer || [];
  window.bloopAnalyticsQueue = window.bloopAnalyticsQueue || [];
  window.gtag = window.gtag || function () { window.dataLayer.push(arguments); };

  // Google Consent Mode v2 default: denied until explicit consent.
  window.gtag("consent", "default", {
    ad_storage: "denied",
    ad_user_data: "denied",
    ad_personalization: "denied",
    analytics_storage: "denied",
    wait_for_update: 500
  });

  let scriptsLoaded = false;

  function loadAnalyticsScripts() {
    if (scriptsLoaded) return;
    scriptsLoaded = true;

    window.gtag("consent", "update", { analytics_storage: "granted" });

    if (CONFIG.ga4MeasurementId && /^G-[A-Z0-9]+$/i.test(CONFIG.ga4MeasurementId)) {
      const gaScript = document.createElement("script");
      gaScript.async = true;
      gaScript.src = `https://www.googletagmanager.com/gtag/js?id=${encodeURIComponent(CONFIG.ga4MeasurementId)}`;
      document.head.appendChild(gaScript);
      window.gtag("js", new Date());
      window.gtag("config", CONFIG.ga4MeasurementId, { anonymize_ip: true });
    }

    if (CONFIG.clarityProjectId && /^[a-z0-9]+$/i.test(CONFIG.clarityProjectId)) {
      (function (c, l, a, r, i, t, y) {
        c[a] = c[a] || function () { (c[a].q = c[a].q || []).push(arguments); };
        t = l.createElement(r);
        t.async = 1;
        t.src = "https://www.clarity.ms/tag/" + i;
        y = l.getElementsByTagName(r)[0];
        y.parentNode.insertBefore(t, y);
      })(window, document, "clarity", "script", CONFIG.clarityProjectId);
    }
  }

  function track(eventName, params = {}) {
    const payload = Object.assign(
      {
        event_name: eventName,
        page_path: location.pathname,
        language: getLang(),
        timestamp: new Date().toISOString()
      },
      params
    );

    window.bloopAnalyticsQueue.push(payload);
    window.dataLayer.push(Object.assign({ event: eventName }, payload));

    if (isDebug) {
      console.info("[Bloop Analytics]", eventName, payload);
    }

    if (getConsent() === "granted") {
      if (CONFIG.ga4MeasurementId && typeof window.gtag === "function") {
        window.gtag("event", eventName, payload);
      }
      if (CONFIG.clarityProjectId && typeof window.clarity === "function") {
        window.clarity("event", eventName);
      }
    }
  }

  window.bloopTrack = track;

  function classifyLink(anchor) {
    const href = anchor.href || "";
    const text = (anchor.textContent || "").trim().slice(0, 80);
    if (/ko-fi\.com/i.test(href) || /colab\.research\.google\.com/i.test(href)) {
      return { event: "colab_kofi_click", label: text, url: href };
    }
    if (/https?:\/\/(www\.)?(x\.com|twitter\.com)\//i.test(href)) {
      return { event: "x_click", label: text, url: href };
    }
    if (/arxiv\.org|huggingface\.co|github\.com\/weikaih04|weikaih04\.github\.io/i.test(href)) {
      return { event: "paper_source_click", label: text, url: href };
    }
    return null;
  }

  function initEventListeners() {
    document.addEventListener("click", event => {
      const anchor = event.target.closest("a[href]");
      if (!anchor) return;
      const info = classifyLink(anchor);
      if (info) {
        const postSlug = new URLSearchParams(location.search).get("p") || undefined;
        track(info.event, {
          link_url: info.url,
          link_text: info.label,
          post_slug: postSlug
        });
      }
    });

    const switcher = document.getElementById("language-switcher");
    if (switcher) {
      let prevLang = switcher.value || getLang();
      switcher.addEventListener("change", event => {
        const nextLang = event.target.value;
        track("language_switch", {
          from_language: prevLang,
          to_language: nextLang,
          post_slug: new URLSearchParams(location.search).get("p") || undefined
        });
        prevLang = nextLang;
        updateConsentCopy(nextLang);
      }, true);
    }

    const postSlug = new URLSearchParams(location.search).get("p");
    if (location.pathname.endsWith("post.html") && postSlug) {
      track("post_open", { post_slug: postSlug });

      const reached = new Set();
      let maxDepth = 0;

      const checkScroll = () => {
        const doc = document.documentElement;
        const scrollable = doc.scrollHeight - window.innerHeight;
        if (scrollable <= 0) return;
        const pct = Math.min(100, Math.round((window.scrollY / scrollable) * 100));
        if (pct > maxDepth) maxDepth = pct;
        [25, 50, 75, 100].forEach(milestone => {
          if (pct >= milestone && !reached.has(milestone)) {
            reached.add(milestone);
            track("reading_progress", { post_slug: postSlug, percent: milestone });
          }
        });
      };

      window.addEventListener("scroll", checkScroll, { passive: true });
      window.addEventListener("pagehide", () => {
        if (maxDepth > 0) {
          track("reading_exit", { post_slug: postSlug, max_percent: maxDepth });
        }
      });
    }
  }

  function injectStyles() {
    if (document.getElementById("bloop-consent-styles")) return;
    const style = document.createElement("style");
    style.id = "bloop-consent-styles";
    style.textContent = `
      .bloop-consent-banner {
        position: fixed;
        left: 16px;
        right: 16px;
        bottom: 16px;
        max-width: 680px;
        margin: 0 auto;
        background: #111827;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 16px 18px;
        color: #e2e8f0;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
        z-index: 9999;
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        font-size: 13px;
        line-height: 1.5;
      }
      .bloop-consent-banner strong { color: #2dd4bf; display: block; margin-bottom: 2px; }
      .bloop-consent-copy { flex: 1 1 320px; }
      .bloop-consent-actions { display: flex; gap: 8px; }
      .bloop-consent-btn {
        cursor: pointer;
        border-radius: 6px;
        padding: 7px 14px;
        font-size: 13px;
        font-weight: 600;
        border: 1px solid #334155;
        background: #0b0f19;
        color: #e2e8f0;
      }
      .bloop-consent-btn.primary {
        background: #2dd4bf;
        border-color: #2dd4bf;
        color: #0b0f19;
      }
      .bloop-consent-manage {
        display: block;
        text-align: center;
        margin: 28px auto 12px;
        font-size: 12px;
        color: #64748b;
        background: none;
        border: none;
        cursor: pointer;
        text-decoration: underline;
      }
      .bloop-consent-manage:hover { color: #94a3b8; }
    `;
    document.head.appendChild(style);
  }

  function renderBanner() {
    const existing = document.getElementById("bloop-consent-banner");
    if (existing) existing.remove();

    const copy = copyByLang[getLang()];
    const banner = document.createElement("div");
    banner.id = "bloop-consent-banner";
    banner.className = "bloop-consent-banner";
    banner.setAttribute("role", "dialog");
    banner.setAttribute("aria-label", copy.title);
    banner.innerHTML = `
      <div class="bloop-consent-copy">
        <strong>${copy.title}</strong>
        <span>${copy.body}</span>
      </div>
      <div class="bloop-consent-actions">
        <button type="button" class="bloop-consent-btn" data-consent="denied">${copy.decline}</button>
        <button type="button" class="bloop-consent-btn primary" data-consent="granted">${copy.accept}</button>
      </div>
    `;

    banner.addEventListener("click", event => {
      const btn = event.target.closest("[data-consent]");
      if (!btn) return;
      const choice = btn.getAttribute("data-consent");
      setConsent(choice);
      banner.remove();
      if (choice === "granted") {
        loadAnalyticsScripts();
      } else {
        window.gtag("consent", "update", { analytics_storage: "denied" });
      }
      track("consent_update", { choice, eea_region: isLikelyEEARegion() });
    });

    document.body.appendChild(banner);
  }

  function updateConsentCopy(lang) {
    const copy = copyByLang[lang === "zh" ? "zh" : "en"];
    const manageBtn = document.getElementById("bloop-consent-manage");
    if (manageBtn) manageBtn.textContent = copy.manage;

    const banner = document.getElementById("bloop-consent-banner");
    if (banner) {
      banner.setAttribute("aria-label", copy.title);
      const titleEl = banner.querySelector(".bloop-consent-copy strong");
      const bodyEl = banner.querySelector(".bloop-consent-copy span");
      const declineBtn = banner.querySelector('[data-consent="denied"]');
      const acceptBtn = banner.querySelector('[data-consent="granted"]');
      if (titleEl) titleEl.textContent = copy.title;
      if (bodyEl) bodyEl.textContent = copy.body;
      if (declineBtn) declineBtn.textContent = copy.decline;
      if (acceptBtn) acceptBtn.textContent = copy.accept;
    }
  }

  function renderManageLink() {
    if (document.getElementById("bloop-consent-manage")) return;
    const copy = copyByLang[getLang()];
    const btn = document.createElement("button");
    btn.id = "bloop-consent-manage";
    btn.type = "button";
    btn.className = "bloop-consent-manage";
    btn.textContent = copy.manage;
    btn.addEventListener("click", renderBanner);
    document.body.appendChild(btn);
  }

  function boot() {
    injectStyles();
    initEventListeners();
    renderManageLink();

    const current = getConsent();
    if (current === "granted") {
      loadAnalyticsScripts();
    } else if (current === null) {
      renderBanner();
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot, { once: true });
  } else {
    boot();
  }
})();
