/* ============================================================
   AI Crop Recommendation — Frontend Logic
   ============================================================ */

document.addEventListener("DOMContentLoaded", () => {

  // ---------- 1. FORM VALIDATION (index.html) ----------
  const form = document.getElementById("cropForm");
  const predictBtn = document.getElementById("predictBtn");
  const loading = document.getElementById("loading");

  if (form) {
    form.addEventListener("submit", (e) => {
      // Validate all inputs
      const fields = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"];
      let valid = true;

      fields.forEach((id) => {
        const el = document.getElementById(id);
        if (!el || el.value === "" || isNaN(el.value)) {
          valid = false;
          el.classList.add("error");
        } else {
          el.classList.remove("error");
        }
      });

      if (!valid) {
        e.preventDefault();
        alert("⚠ Please fill all fields with valid numbers.");
        return;
      }

      // Show loading spinner
      if (predictBtn) {
        predictBtn.disabled = true;
        predictBtn.textContent = "⏳ Predicting...";
      }
      if (loading) loading.classList.remove("hidden");
    });
  }

  // ---------- 2. LIVE INPUT HIGHLIGHT ----------
  document.querySelectorAll("input").forEach((input) => {
    input.addEventListener("input", () => {
      if (input.value && !isNaN(input.value)) {
        input.classList.remove("error");
      }
    });
  });

  // ---------- 3. ANIMATE CONFIDENCE BAR (result.html) ----------
  const confidenceFill = document.querySelector(".confidence-fill");
  if (confidenceFill) {
    const targetWidth = confidenceFill.style.width;
    confidenceFill.style.width = "0%";
    setTimeout(() => {
      confidenceFill.style.width = targetWidth;
    }, 200);
  }

});