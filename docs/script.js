const copyButton = document.querySelector("[data-copy]");
const copyStatus = document.querySelector(".copy-status");

copyButton?.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(copyButton.dataset.copy || "");
    copyStatus.textContent = "Copied";
  } catch {
    copyStatus.textContent = "Copy unavailable";
  }
});
