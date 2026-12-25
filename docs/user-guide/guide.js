(() => {
  "use strict";

  const $ = selector => document.querySelector(selector);
  const cn = document.documentElement.lang.startsWith("zh");
  const menu = $("details.mobile");
  const chapterLabel = menu.querySelector("summary span");
  const links = document.querySelectorAll("aside nav a, .mobile nav a");
  const language = $("a.language");
  const alternate = language.getAttribute("href");
  const bar = $(".reading");
  const sections = [...document.querySelectorAll("main section[id]")];
  const anchors = [...document.querySelectorAll("main section[id], main article[id], main details.faq[id]")];
  const photo = $("#photo");
  const search = $("#search");
  const query = $("#query");
  const matches = $("#matches");
  const searchButton = $("[data-search]");
  const printButton = $("#print");
  const mobile = matchMedia("(max-width: 880px)");

  function title(element) {
    const heading = element.querySelector("h2, h3, summary").cloneNode(true);
    heading.querySelector("span")?.remove();
    return heading.textContent.trim();
  }

  const titles = new Map(anchors.map(node => [node, title(node)]));
  const offset = () => mobile.matches ? 118 : 84;
  const pageEnd = () => Math.max(0, document.documentElement.scrollHeight - innerHeight);
  const position = node => Math.max(0, Math.min(pageEnd(), scrollY + node.getBoundingClientRect().top - offset()));
  const currentTarget = () => document.getElementById(location.hash.slice(1));
  let chapter;

  function update() {
    const end = pageEnd();
    bar.style.transform = "scaleX(" + (end ? Math.max(0, Math.min(1, scrollY / end)) : 0) + ")";
    let active;
    for (const node of anchors) {
      if (node.getBoundingClientRect().top > 130) break;
      active = node;
    }
    // Near the footer several links can all reach the end of the page.
    // Preserve a requested FAQ or subheading until the reader scrolls away.
    const requested = currentTarget();
    if (anchors.includes(requested) && Math.abs(position(requested) - scrollY) <= 2) {
      active = requested;
    }
    if (scrollY <= 1) active = undefined;
    language.href = alternate + (active ? "#" + active.id : "");
    const next = ["deepseek", "results-3"].includes(active?.id) ? active : active?.closest("section") || sections[0];
    if (next !== chapter) {
      chapter = next;
      chapterLabel.textContent = titles.get(chapter);
      for (const link of links) {
        if (link.hash === "#" + chapter.id) link.setAttribute("aria-current", "location");
        else link.removeAttribute("aria-current");
      }
    }
  }

  let queued = false;
  function scheduleUpdate() {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; update(); });
  }
  window.addEventListener("scroll", scheduleUpdate, {passive: true});
  window.addEventListener("resize", scheduleUpdate);
  language.addEventListener("click", update);

  function jump() {
    const node = currentTarget();
    if (!node || (node.id !== "top" && !anchors.includes(node))) return;
    if (node.matches("details.faq")) node.open = true;
    if (node !== document.body) {
      if (!node.hasAttribute("tabindex")) node.tabIndex = -1;
      node.focus({preventScroll: true});
    }
    window.scrollTo({top: node.id === "top" ? 0 : position(node), behavior: "instant"});
    update();
  }

  function plainClick(event) {
    return !event.defaultPrevented && event.button === 0 && !event.ctrlKey &&
      !event.metaKey && !event.shiftKey && !event.altKey;
  }
  document.addEventListener("click", event => {
    const link = event.target.closest('a[href^="#"]');
    if (!link || !plainClick(event)) return;
    const node = document.getElementById(link.hash.slice(1));
    if (!node || (node.id !== "top" && !anchors.includes(node))) return;
    event.preventDefault();
    if (search.open) {
      const notes = node.querySelector(":scope > details.key-notes");
      const term = query.value.trim().toLowerCase();
      if (notes && term && notes.textContent.toLowerCase().includes(term)) notes.open = true;
      search.close();
    }
    menu.open = false;
    // Close the sticky table of contents before measuring the target position.
    if (location.hash !== link.hash) location.hash = link.hash;
    jump();
  });
  window.addEventListener("hashchange", jump);
  window.addEventListener("pageshow", event => {
    if (!event.persisted && location.hash) jump();
    update();
  });
  document.querySelectorAll("details.faq, details.key-notes").forEach(item => item.addEventListener("toggle", scheduleUpdate));
  update();

  // Build a text-only index from the current edition, including collapsed answers.
  // Child articles and questions have their own anchors and must not match twice.
  const index = anchors.map(node => {
    const content = [...node.children]
      .filter(child => !child.matches("article, details.faq, nav, h2, h3, summary, figure"))
      .map(child => child.textContent).join(" ").replace(/\s+/g, " ").trim();
    const text = content || [...node.querySelectorAll("article[id], .faq[id]")].map(child => titles.get(child)).join(" · ");
    const heading = titles.get(node);
    return {id: node.id, heading, text, key: heading.toLowerCase(), body: text.toLowerCase()};
  });

  function searchGuide() {
    const term = query.value.trim().toLowerCase();
    matches.replaceChildren();
    matches.scrollTop = 0;
    const hits = term ? index.filter(entry => entry.key.includes(term) || entry.body.includes(term)) : [];
    if (!hits.length) {
      const notice = document.createElement("p");
      notice.textContent = term
        ? (cn ? "没有匹配的内容，请换个关键词。" : "No matches. Try a different keyword.")
        : (cn ? "输入关键词搜索手册，例如 RMSE 或 MODFLOW。" : "Search the guide for a term such as RMSE or MODFLOW.");
      matches.append(notice);
      return;
    }
    hits.sort((a, b) => Number(b.key.includes(term)) - Number(a.key.includes(term)));
    const width = cn ? 76 : 148;
    for (const entry of hits) {
      const first = Math.max(0, entry.body.indexOf(term) - Math.floor(width / 3));
      const end = first + width;
      const link = document.createElement("a");
      const heading = document.createElement("strong");
      const snippet = document.createElement("span");
      link.href = "#" + entry.id;
      heading.textContent = entry.heading;
      snippet.textContent = (first ? "…" : "") + entry.text.slice(first, end) + (end < entry.text.length ? "…" : "");
      for (const label of [heading, snippet]) {
        const text = label.textContent;
        const start = text.toLowerCase().indexOf(term);
        if (start < 0) continue;
        const mark = document.createElement("mark");
        mark.textContent = text.slice(start, start + term.length);
        label.replaceChildren(text.slice(0, start), mark, text.slice(start + term.length));
      }
      link.append(heading, snippet);
      matches.append(link);
    }
  }

  function openSearch() {
    menu.open = false;
    if (photo.open) photo.close();
    if (!search.open) {
      query.value = "";
      searchGuide();
      search.showModal();
    }
    query.focus();
    query.select();
  }
  if (search.showModal) {
    searchButton.hidden = false;
    searchButton.addEventListener("click", openSearch);
    query.addEventListener("input", searchGuide);
    query.addEventListener("keydown", event => {
      if (event.key === "Enter" && !event.isComposing) {
        event.preventDefault();
        matches.querySelector("a")?.click();
      }
    });
  }
  document.addEventListener("keydown", event => {
    if (event.isComposing) return;
    if (search.showModal && (event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
      event.preventDefault();
      openSearch();
    } else if (event.key === "Escape") {
      if (search.open || photo.open) {
        event.preventDefault();
        (search.open ? search : photo).close();
      } else if (menu.open) {
        menu.open = false;
        menu.querySelector("summary").focus();
      }
    }
  });

  if (photo.showModal) {
    for (const link of document.querySelectorAll(".zoom")) {
      link.addEventListener("click", event => {
        if (!plainClick(event)) return;
        event.preventDefault();
        const image = photo.querySelector("img");
        image.src = link.href;
        image.alt = link.querySelector("img").alt;
        photo.showModal();
        const plans = link.closest(".choice-shot");
        photo.scrollTo(0, plans ? photo.scrollHeight : 0);
        if (plans) image.decode().then(() => {
          if (photo.open && image.src === link.href) photo.scrollTop = photo.scrollHeight;
        }).catch(() => {});

      });
    }
  }
  for (const dialog of [photo, search]) {
    dialog.addEventListener("click", event => {
      if (event.target !== dialog) return;
      const box = dialog.getBoundingClientRect();
      if (event.clientX < box.left || event.clientX > box.right ||
          event.clientY < box.top || event.clientY > box.bottom) dialog.close();
    });
  }

  let closedQuestions;
  window.addEventListener("beforeprint", () => {
    if (closedQuestions) return;
    closedQuestions = [...document.querySelectorAll("details.faq:not([open]), details.key-notes:not([open])")];
    for (const item of closedQuestions) item.open = true;
  });
  window.addEventListener("afterprint", () => {
    for (const item of closedQuestions || []) item.open = false;
    closedQuestions = undefined;
    scheduleUpdate();
  });
  printButton.hidden = false;
  printButton.addEventListener("click", () => window.print());
})();
