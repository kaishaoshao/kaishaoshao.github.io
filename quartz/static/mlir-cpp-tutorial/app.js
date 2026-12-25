// MLIR C++ 零基础教程 · 网页版交互逻辑（完全离线可用）

(function () {
  // 1. 主题切换（记住用户偏好）
  const root = document.documentElement;
  const savedTheme = localStorage.getItem("mlir-tutorial-theme");
  if (savedTheme === "dark") {
    root.classList.add("dark");
  }

  function syncThemeButtons() {
    const isDark = root.classList.contains("dark");
    document.querySelectorAll("[data-theme-toggle]").forEach((btn) => {
      btn.textContent = isDark ? "☀️ 浅色" : "🌙 深色";
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    syncThemeButtons();

    document.querySelectorAll("[data-theme-toggle]").forEach((btn) => {
      btn.addEventListener("click", () => {
        root.classList.toggle("dark");
        localStorage.setItem(
          "mlir-tutorial-theme",
          root.classList.contains("dark") ? "dark" : "light"
        );
        syncThemeButtons();
      });
    });

    // 2. 移动端侧边栏开关
    const sidebar = document.getElementById("sidebar");
    const menuBtn = document.getElementById("mobile-menu-btn");
    if (menuBtn && sidebar) {
      menuBtn.addEventListener("click", () => {
        sidebar.classList.toggle("open");
      });
    }

    // 3. 顶部阅读进度条
    const progressBar = document.getElementById("progress-bar");
    function updateProgress() {
      if (!progressBar) return;
      const scrollTop = window.scrollY;
      const docHeight =
        document.documentElement.scrollHeight - window.innerHeight;
      const pct = docHeight > 0 ? Math.min(100, (scrollTop / docHeight) * 100) : 0;
      progressBar.style.width = pct + "%";
    }
    window.addEventListener("scroll", updateProgress, { passive: true });
    updateProgress();

    // 4. 侧边栏章节搜索过滤
    const searchInput = document.getElementById("nav-search");
    if (searchInput) {
      searchInput.addEventListener("input", () => {
        const q = searchInput.value.trim().toLowerCase();
        document.querySelectorAll(".nav-link").forEach((a) => {
          const text = a.textContent.toLowerCase();
          a.style.display = !q || text.includes(q) ? "" : "none";
        });
      });
    }

    // 5. 自动生成右侧 TOC 并随滚动高亮
    const tocList = document.getElementById("toc-list");
    const article = document.querySelector(".article");
    if (tocList && article) {
      const headings = Array.from(article.querySelectorAll("h2, h3")).filter(
        (h) => h.id
      );
      if (headings.length === 0) {
        const aside = document.querySelector(".toc-aside");
        if (aside) aside.style.display = "none";
      } else {
        headings.forEach((h) => {
          const li = document.createElement("li");
          li.className = h.tagName === "H3" ? "toc-h3" : "toc-h2";
          const a = document.createElement("a");
          a.href = "#" + h.id;
          a.textContent = h.textContent;
          li.appendChild(a);
          tocList.appendChild(li);
        });

        const tocLinks = Array.from(tocList.querySelectorAll("a"));
        const observer = new IntersectionObserver(
          (entries) => {
            entries.forEach((entry) => {
              if (entry.isIntersecting) {
                const id = entry.target.id;
                tocLinks.forEach((link) => {
                  link.classList.toggle("active", link.getAttribute("href") === "#" + id);
                });
              }
            });
          },
          { rootMargin: "-12% 0px -75% 0px" }
        );
        headings.forEach((h) => observer.observe(h));
      }
    }

    // 6. 代码块一键复制
    document.querySelectorAll("[data-copy-target]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const codeEl = btn.closest(".code-block")?.querySelector("pre code");
        if (!codeEl) return;
        try {
          await navigator.clipboard.writeText(codeEl.textContent);
          const prev = btn.textContent;
          btn.textContent = "✓ 已复制";
          setTimeout(() => (btn.textContent = prev), 1400);
        } catch {
          btn.textContent = "请手动复制";
        }
      });
    });

    // 7. 内联源码预览弹窗（点击正文中的 examples/L*.cpp 链接直接打开完整代码）
    const modal = document.getElementById("code-modal");
    const modalFile = document.getElementById("modal-filename");
    const modalCmd = document.getElementById("modal-cmd");
    const modalCode = document.getElementById("modal-code");
    const modalCopy = document.getElementById("modal-copy");
    const modalClose = document.getElementById("modal-close");

    function openExampleModal(filename) {
      const store = window.TUTORIAL_EXAMPLES || {};
      const item = store[filename];
      if (!item || !modal) return false;
      modalFile.textContent = "examples/" + filename;
      modalCmd.textContent = item.cmd;
      modalCode.innerHTML = item.html;
      modalCode.dataset.raw = item.raw;
      modal.classList.add("open");
      return true;
    }

    document.querySelectorAll("[data-example-file]").forEach((el) => {
      el.addEventListener("click", (e) => {
        const fname = el.getAttribute("data-example-file");
        if (openExampleModal(fname)) {
          e.preventDefault();
        }
      });
    });

    if (modalClose && modal) {
      modalClose.addEventListener("click", () => modal.classList.remove("open"));
      modal.addEventListener("click", (e) => {
        if (e.target === modal) modal.classList.remove("open");
      });
      document.addEventListener("keydown", (e) => {
        if (e.key === "Escape") modal.classList.remove("open");
      });
    }

    if (modalCopy && modalCode) {
      modalCopy.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(modalCode.dataset.raw || "");
          modalCopy.textContent = "✓ 已复制源码";
          setTimeout(() => (modalCopy.textContent = "复制源码"), 1400);
        } catch {
          modalCopy.textContent = "请手动复制";
        }
      });
    }

    // 8. 代码实验室标签过滤（examples.html）
    const filterBtns = document.querySelectorAll("[data-filter-tier]");
    if (filterBtns.length > 0) {
      filterBtns.forEach((btn) => {
        btn.addEventListener("click", () => {
          const tier = btn.getAttribute("data-filter-tier");
          filterBtns.forEach((b) => b.classList.toggle("active", b === btn));
          document.querySelectorAll(".example-card").forEach((card) => {
            const cardTier = card.getAttribute("data-tier");
            card.style.display = tier === "ALL" || cardTier === tier ? "" : "none";
          });
        });
      });
    }
  });
})();
