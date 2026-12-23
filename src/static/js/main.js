// =========================================================
// 1. LOGIKA INTI TOMBOL & TAB (JALAN DULUAN, ANTI-MACET)
// =========================================================
let motionApi = null;

function safeAnimate(el, keyframes, options) {
  if (!el || !motionApi || typeof motionApi.animate !== "function") return;
  try {
    motionApi.animate(el, keyframes, options);
  } catch (e) {}
}

// --- Chart.js Performa & Hasil Latih ---
const charts = {};

function getChartColors() {
  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
  return {
    text: isDark ? "#f4f1ea" : "#111111",
    grid: isDark ? "rgba(244,241,234,0.16)" : "rgba(17,17,17,0.14)",
  };
}

function buildChart(id, labels, datasets, yTitle) {
  const canvas = document.getElementById(id);
  if (!canvas || typeof Chart === "undefined") return;
  if (charts[id]) charts[id].destroy();
  const c = getChartColors();
  charts[id] = new Chart(canvas, {
    type: "line",
    data: { labels, datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: c.text, font: { family: "JetBrains Mono", size: 10 } } },
      },
      scales: {
        x: { ticks: { color: c.text, font: { family: "JetBrains Mono", size: 9 } }, grid: { color: c.grid } },
        y: {
          title: { display: true, text: yTitle, color: c.text, font: { family: "JetBrains Mono", size: 10 } },
          ticks: { color: c.text, font: { family: "JetBrains Mono", size: 9 } },
          grid: { color: c.grid },
        },
      },
    },
  });
}

function renderVisibleCharts() {
  const imgLabels = ["E1","E2","E3","E4","E5","E6","E7","E8","E9","E10","E11","E12","E13","E14","E15","FT1","FT2","FT3","FT4","FT5"];
  buildChart("chartImageAcc", imgLabels, [
    { label: "Train Acc (%)", data: [54.25,66.62,73.12,73.37,77.38,77.38,80.25,81.75,83.38,82.00,83.38,85.25,86.62,85.00,86.37,86.00,86.00,87.75,88.75,89.00], borderColor: "#1B499B", backgroundColor: "#1B499B", borderWidth: 2.5, tension: 0.2 },
    { label: "Val Acc (%)", data: [70.00,72.00,73.00,78.50,81.50,82.00,82.50,85.00,81.00,85.00,87.00,87.00,87.50,85.00,86.50,89.00,88.00,88.50,88.50,91.00], borderColor: "#D9381E", backgroundColor: "#D9381E", borderWidth: 2.5, tension: 0.2 },
  ], "Accuracy (%)");

  buildChart("chartImageLoss", imgLabels, [
    { label: "Train Loss", data: [0.7598,0.6195,0.5495,0.5281,0.4811,0.4607,0.4397,0.3937,0.3881,0.3863,0.3807,0.3518,0.3371,0.3605,0.3263,0.3395,0.3298,0.3044,0.2711,0.2536], borderColor: "#1B499B", backgroundColor: "#1B499B", borderWidth: 2.5, tension: 0.2 },
    { label: "Val Loss", data: [0.5651,0.5070,0.5038,0.4409,0.3881,0.3648,0.3637,0.3396,0.3918,0.3326,0.3160,0.3093,0.3175,0.3229,0.3255,0.2978,0.2953,0.2877,0.2906,0.2528], borderColor: "#D9381E", backgroundColor: "#D9381E", borderWidth: 2.5, tension: 0.2 },
  ], "Loss");

  buildChart("chartTabularAcc", ["Epoch 0", "Epoch 10", "Epoch 20", "Epoch 30"], [
    { label: "TL Val Acc (%)", data: [70.59, 94.12, 100.0, 100.0], borderColor: "#1B499B", backgroundColor: "#1B499B", borderWidth: 3, tension: 0.2 },
    { label: "TL Train Acc (%)", data: [65.67, 98.51, 100.0, 100.0], borderColor: "#F2B705", backgroundColor: "#F2B705", borderWidth: 2.5, borderDash: [5, 4], tension: 0.2 },
    { label: "Dari Nol Val Acc (%)", data: [58.82, 88.24, 100.0, null], borderColor: "#D9381E", backgroundColor: "#D9381E", borderWidth: 2, tension: 0.2 },
  ], "Accuracy (%)");

  buildChart("chartTabularLoss", ["Epoch 0", "Epoch 10", "Epoch 20", "Epoch 30"], [
    { label: "TabNet TL Loss", data: [2.6738, 0.2736, 0.1472, 0.0862], borderColor: "#1B499B", backgroundColor: "#1B499B", borderWidth: 3, tension: 0.2 },
    { label: "TabNet Dari Nol Loss", data: [2.8228, 0.2631, 0.0506, null], borderColor: "#D9381E", backgroundColor: "#D9381E", borderWidth: 2.5, borderDash: [5, 4], tension: 0.2 },
  ], "Loss");

  buildChart("chartTextAcc", ["Epoch 1", "Epoch 2", "Epoch 3"], [
    { label: "Train Acc (%)", data: [87.11, 94.05, 96.78], borderColor: "#1B499B", backgroundColor: "#1B499B", borderWidth: 3, tension: 0.2 },
    { label: "Val Acc (%)", data: [90.26, 92.80, 95.97], borderColor: "#F2B705", backgroundColor: "#F2B705", borderWidth: 3, tension: 0.2 },
  ], "Accuracy (%)");

  buildChart("chartTextLoss", ["Epoch 1", "Epoch 2", "Epoch 3"], [
    { label: "Train Loss", data: [0.3262, 0.1441, 0.0764], borderColor: "#1B499B", backgroundColor: "#1B499B", borderWidth: 3, tension: 0.2 },
    { label: "Val Loss", data: [0.2771, 0.1741, 0.1484], borderColor: "#D9381E", backgroundColor: "#D9381E", borderWidth: 3, tension: 0.2 },
  ], "Loss");
}

// --- Sub-Tab Switcher ---
function activateSubtab(targetId) {
  document.querySelectorAll(".subtab-btn").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.subtab === targetId);
  });
  document.querySelectorAll(".subtab-panel").forEach((panel) => {
    const active = panel.id === targetId;
    panel.classList.toggle("is-active", active);
    if (active) {
      safeAnimate(panel, { opacity: [0.3, 1], y: [14, 0] }, { duration: 0.3 });
    }
  });
  if (targetId && targetId.endsWith("-train")) {
    setTimeout(renderVisibleCharts, 40);
  }
}

// --- Sync label Mode Malam ---
function syncThemeLabel() {
  const btn = document.getElementById("themeToggle");
  if (!btn) return;
  btn.textContent = document.documentElement.getAttribute("data-theme") === "dark" ? "DAY" : "NIGHT";
}
syncThemeLabel();

// --- Event Delegation Global (Semua tombol pasti selalu terpencet!) ---
document.addEventListener("click", (e) => {
  // 1) Tombol Sub-Tab (01. Uji Coba | 02. Deskripsi | 03. Performa | 04. Dataset)
  const subtabBtn = e.target.closest(".subtab-btn");
  if (subtabBtn && subtabBtn.dataset.subtab) {
    activateSubtab(subtabBtn.dataset.subtab);
    return;
  }

  // 2) Tombol NIGHT / DAY Mode Malam
  const themeBtn = e.target.closest("#themeToggle");
  if (themeBtn) {
    const root = document.documentElement;
    const isDark = root.getAttribute("data-theme") === "dark";
    if (isDark) {
      root.removeAttribute("data-theme");
      localStorage.setItem("bauhaus-theme", "light");
    } else {
      root.setAttribute("data-theme", "dark");
      localStorage.setItem("bauhaus-theme", "dark");
    }
    syncThemeLabel();
    renderVisibleCharts();
    safeAnimate(themeBtn, { scale: [0.88, 1.08, 1] }, { duration: 0.25 });
    return;
  }

  // 3) Tombol "Isi Form" di Tab Dataset Tabular
  const quickTab = e.target.closest("[data-quick-tab]");
  if (quickTab) {
    try {
      const row = JSON.parse(quickTab.dataset.quickTab);
      Object.entries(row).forEach(([col, val]) => {
        const inp = document.querySelector(`input[name="${col}"]`);
        if (inp) inp.value = val;
      });
      activateSubtab("tabular-test");
    } catch (err) {
      console.error("Gagal parse data-quick-tab:", err);
    }
    return;
  }

  // 4) Tombol "Isi Form" di Tab Dataset Text
  const quickText = e.target.closest("[data-quick-text]");
  if (quickText) {
    const area = document.querySelector('textarea[name="input_text"]');
    if (area) area.value = quickText.dataset.quickText;
    activateSubtab("text-test");
    return;
  }

  // 5) Smooth Scroll untuk anchor #models-section
  const anchor = e.target.closest('a[href^="#"]');
  if (anchor) {
    const target = document.querySelector(anchor.getAttribute("href"));
    if (target) {
      e.preventDefault();
      if (window.__lenis) {
        window.__lenis.scrollTo(target, { offset: -72 });
      } else {
        target.scrollIntoView({ behavior: "smooth" });
      }
    }
  }
});

// --- Live Preview Gambar ---
const imageInput = document.getElementById("imageInput");
const previewWrapper = document.getElementById("previewWrapper");
const imagePreview = document.getElementById("imagePreview");
if (imageInput && previewWrapper && imagePreview) {
  imageInput.addEventListener("change", (e) => {
    const file = e.target.files[0];
    if (!file) return;
    imagePreview.src = URL.createObjectURL(file);
    previewWrapper.classList.remove("hidden");
  });
}

// --- Pastikan bar probabilitas selalu terisi walaupun Motion belum siap ---
document.querySelectorAll("[data-prob-bar]").forEach((bar) => {
  bar.style.width = bar.dataset.probBar || "0%";
});

// =========================================================
// 2. LENIS + GSAP + SCROLLTRIGGER (AMAN DALAM TRY/CATCH)
// =========================================================
try {
  if (typeof gsap !== "undefined" && typeof ScrollTrigger !== "undefined") {
    gsap.registerPlugin(ScrollTrigger);

    if (typeof Lenis !== "undefined") {
      const lenis = new Lenis({
        duration: 1.15,
        easing: (t) => Math.min(1, 1.001 - Math.pow(2, -10 * t)),
        smoothWheel: true,
      });
      window.__lenis = lenis;
      lenis.on("scroll", ScrollTrigger.update);
      gsap.ticker.add((time) => lenis.raf(time * 1000));
      gsap.ticker.lagSmoothing(0);
    }

    document.querySelectorAll("[data-split-words]").forEach((el) => {
      const words = el.textContent.trim().split(/\s+/);
      el.innerHTML = words
        .map((w) => `<span class="word-mask"><span class="word-inner">${w}</span></span>`)
        .join("");
      const targets = el.querySelectorAll(".word-inner");
      const isHero = el.dataset.splitWords === "hero";
      gsap.from(targets, {
        yPercent: 115,
        opacity: 0,
        duration: 0.75,
        stagger: 0.07,
        ease: "power3.out",
        ...(isHero
          ? {}
          : { scrollTrigger: { trigger: el, start: "top 86%", toggleActions: "play none none reverse" } }),
      });
    });

    gsap.utils.toArray("[data-geo-spin]").forEach((shape) => {
      gsap.to(shape, {
        rotation: 90,
        y: -28,
        ease: "none",
        scrollTrigger: { trigger: shape, start: "top bottom", end: "bottom top", scrub: true },
      });
    });
  }
} catch (err) {
  console.warn("GSAP/Lenis dilewati:", err);
}

// =========================================================
// 3. MOTION ANIMATION (DYNAMIC IMPORT — TIDAK MEMBLOKIR UI)
// =========================================================
import("https://cdn.jsdelivr.net/npm/motion@11.15.0/+esm")
  .then((mod) => {
    motionApi = mod;
    const { animate, hover, spring } = mod;

    if (typeof hover === "function") {
      document.querySelectorAll(".bauhaus-card[data-interactive]").forEach((card) => {
        hover(card, () => {
          animate(card, { x: -3, y: -3 }, { type: spring, stiffness: 380, damping: 22 });
          return () => animate(card, { x: 0, y: 0 }, { type: spring, stiffness: 380, damping: 22 });
        });
      });

      document.querySelectorAll(".bauhaus-btn, .bauhaus-btn-secondary").forEach((btn) => {
        hover(btn, () => {
          animate(btn, { scale: 1.03 }, { type: spring, stiffness: 450, damping: 20 });
          return () => animate(btn, { scale: 1 }, { type: spring, stiffness: 450, damping: 20 });
        });
      });
    }

    const resultPanel = document.querySelector("[data-result-panel]");
    if (resultPanel) {
      animate(resultPanel, { opacity: [0, 1], y: [20, 0] }, { type: spring, stiffness: 280, damping: 24 });
    }

    document.querySelectorAll("[data-prob-bar]").forEach((bar, i) => {
      animate(bar, { width: ["0%", bar.dataset.probBar || "0%"] }, { duration: 0.65, delay: 0.08 + i * 0.08 });
    });
  })
  .catch((err) => {
    console.warn("Motion CDN tidak termuat, tombol tetap normal:", err);
  });