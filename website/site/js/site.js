// Looping demo videos play only while on screen, so a page full of clips stays light.
// With reduced motion requested, they don't autoplay and show their controls instead.
(() => {
  const videos = document.querySelectorAll("video[data-loop]");
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  for (const v of videos) {
    v.muted = true;
    v.loop = true;
    v.playsInline = true;
    if (reduce) v.controls = true;
  }
  if (reduce || !("IntersectionObserver" in window)) return;

  const seen = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (e.isIntersecting) e.target.play().catch(() => {});
      else e.target.pause();
    }
  }, { threshold: 0.25 });
  videos.forEach((v) => seen.observe(v));
})();
