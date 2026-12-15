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

// Figure links open in place so readers can inspect an image without leaving the write-up.
(() => {
  const links = [...document.querySelectorAll("figure > a")]
    .filter((link) => link.querySelector("img"));
  if (!links.length) return;

  const lightbox = document.createElement("dialog");
  lightbox.className = "lightbox";
  lightbox.innerHTML = '<button class="lightbox-close" type="button" aria-label="Close enlarged image">×</button><img alt="">';
  document.body.append(lightbox);

  const image = lightbox.querySelector("img");
  const close = () => lightbox.close();
  lightbox.querySelector("button").addEventListener("click", close);
  lightbox.addEventListener("click", (event) => {
    if (event.target === lightbox) close();
  });

  for (const link of links) {
    link.addEventListener("click", (event) => {
      event.preventDefault();
      const source = link.querySelector("img");
      image.src = link.href;
      image.alt = source.alt;
      lightbox.showModal();
    });
  }
})();
