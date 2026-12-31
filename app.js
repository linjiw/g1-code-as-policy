"use strict";
const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
let english = false;
const subtitles = URL.createObjectURL(new Blob([DEMOS.captions], { type: "text/vtt" }));
const say = (cn, en) => (english ? en : cn);
const icon = (key) => '<svg aria-hidden="true"><use href="#' + key + '"/></svg>';
const names = {
  tour: ["连续三站", "Three stops"],
  chain: ["穿越长廊", "Corridor"],
  gem: ["穿越障碍区", "Obstacles"],
  sprint: ["直线加速", "Sprint"],
  bend: ["高速转弯", "Tight turn"],
  rocks: ["走过碎石", "Rubble"],
  jump: ["连续跨槛", "Two hurdles"],
  duck: ["俯身过梁", "Low beam"],
  wbp: ["跨槛后俯身", "Jump and duck"],
  maze: ["穿过两间房", "Two rooms"],
  office: ["绕过隔板", "Office partitions"],
  slalom: ["连续绕桩", "Slalom"],
};
const stories = {
  tour: {
    narrative: ["穿门、折返，再俯身穿过低梁。", "Through a doorway, back around and under a low beam."],
    times: [0, 9.56, 31.2],
    labels: [
      ["前往第一站", "First stop"],
      ["穿过窄门", "Narrow doorway"],
      ["折返过梁", "Return under the beam"],
    ],
    mod: 4,
  },
  chain: {
    narrative: ["G1 随着梁的高度调整姿势。", "G1 adjusts its height to fit under each beam."],
    times: [0, 10.6, 24],
    labels: [
      ["起步", "Start"],
      ["俯身前进", "Duck under the beams"],
      ["走向出口", "Approach the exit"],
    ],
    mod: 2,
  },
  gem: {
    narrative: ["跨过障碍后，G1 转向绕开前方的碎块。", "After landing, G1 turns to avoid the debris ahead."],
    times: [0, 8.1, 17],
    labels: [
      ["进入通道", "Enter the passage"],
      ["起跳与落地", "Jump and land"],
      ["绕开障碍", "Go around the debris"],
    ],
    mod: 3,
  },
};
const library = Object.keys(names).filter((key) => !stories[key]);
const modules = [
  ["转弯", "Turn", "bend", 0, "弯越急，速度越慢。", "G1 slows down for tighter turns."],
  [
    "落脚",
    "Step",
    "rocks",
    8.2,
    "落脚时，脚掌要与石块边缘保持距离。",
    "Keep the whole foot away from the edge.",
  ],
  [
    "俯身",
    "Duck",
    "duck",
    6.3,
    "横梁越低，G1 蹲得越低。",
    "The height of the beam determines how low to duck.",
  ],
  [
    "跨槛",
    "Jump",
    "jump",
    5.9,
    "起跳前，检查脚能否越过门槛的前后边缘。",
    "Check that the jump clears both edges of the hurdle.",
  ],
  [
    "到站",
    "Stop",
    "tour",
    7.5,
    "到达当前目标后，再前往下一站。",
    "Reach each stop before moving to the next.",
  ],
  [
    "测距",
    "Scan",
    "slalom",
    6,
    "相机和雷达朝同一方向测距时，取较近的读数。",
    "Use the closer of the camera and laser readings in each direction.",
  ],
];
let current = "tour",
  active = 0,
  playing = "";
const title = (key) => say(...names[key]);
const stamp = (s) =>
  String(Math.floor(s / 60)).padStart(2, "0") + ":" + String(Math.floor(s % 60)).padStart(2, "0");
const duration = (key) => stamp(Math.round(DEMOS.clips[key].seconds));
const distance = (key) => DEMOS.clips[key].metres.toFixed(1) + " m";
const staticText = $$("[data-en]").map((el) => [el, el.textContent, el.dataset.en]);
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const hero = $("#hero"),
  player = $("#player"),
  film = $("#film"),
  long = $("#longFilm"),
  snippet = $("#snippetClip");
let paused = reduced.matches;
const play = (video) => video.play().catch(() => {});
function button(text, fn, selected) {
  const b = document.createElement("button");
  b.type = "button";
  b.textContent = text;
  if (selected !== undefined) b.setAttribute("aria-pressed", String(selected));
  b.onclick = fn;
  return b;
}
function linkVideo(v, name) {
  if (v.dataset.key === name) return;
  v.pause();
  v.dataset.key = name;
  v.poster = "media/" + name + ".webp";
  v.src = "media/" + name + ".mp4";
}
long.dataset.key = "tour";
function heroState() {
  $("#toggle").innerHTML = icon(hero.paused ? "play" : "pause");
  $("#toggle").ariaLabel = hero.paused
    ? say("播放背景", "Play background")
    : say("暂停背景", "Pause background");
}
function syncHero() {
  if (!paused && !player.open && !document.hidden && hero.getBoundingClientRect().bottom > 0) play(hero);
  else hero.pause();
}
hero.onplay = hero.onpause = heroState;
$("#toggle").onclick = () => {
  paused = !hero.paused;
  syncHero();
};
new IntersectionObserver(syncHero).observe(hero);
document.addEventListener("visibilitychange", syncHero);
function openFilm(id) {
  playing = id;
  hero.pause();
  long.pause();
  snippet.pause();
  const trailer = id === "trailer";
  const key = trailer ? "code-as-policy" : id;
  $("#playerTitle").textContent = trailer ? "Code as Policy" : title(id);
  $("#filmMeta").textContent = trailer ? "01:00" : duration(id) + "  ·  " + distance(id);
  film.replaceChildren();
  film.poster = trailer ? "media/cover.webp?rev=2" : "media/" + key + ".webp";
  film.src = "media/" + key + ".mp4" + (trailer ? "?rev=2" : "");
  if (trailer) {
    const track = document.createElement("track");
    Object.assign(track, { kind: "subtitles", label: "中文", srclang: "zh", src: subtitles });
    film.append(track);
  }
  $("#saveFilm").href = film.src;
  $("#saveFilm").download = (trailer ? key : names[id][1].toLowerCase().replaceAll(" ", "-")) + ".mp4";
  $("#nextFilm").hidden = trailer;
  if (!player.open) player.showModal();
  document.documentElement.classList.add("locked");
  play(film);
}
$("#trailer").onclick = () => openFilm("trailer");
$("#nextFilm").onclick = () => openFilm(library[(library.indexOf(playing) + 1) % library.length]);
$("#dismiss").onclick = () => player.close();
player.onclick = (e) => {
  if (e.target === player) player.close();
};
player.onclose = () => {
  film.pause();
  film.removeAttribute("src");
  film.replaceChildren();
  film.load();
  document.documentElement.classList.remove("locked");
  syncHero();
};
$("#longPlay").onclick = () => play(long);
long.onplay = () => {
  snippet.pause();
  long.controls = true;
  $("#longPlay").hidden = true;
};
long.onended = () => {
  long.controls = false;
  $("#longPlay").hidden = false;
};
function progress() {
  const part = stories[current].times.filter((t) => t <= long.currentTime + 0.01).length - 1;
  $$("#chapters button").forEach((b, i) => b.classList.toggle("now", part === i));
}
long.ontimeupdate = progress;
function selectLong(key) {
  const story = stories[key];
  if (key !== current) {
    long.controls = false;
    $("#longPlay").hidden = false;
    linkVideo(long, key);
  }
  current = key;
  $("#vidInfo").textContent = duration(key) + "  ·  " + distance(key);
  $("#vidTitle").textContent = title(key);
  $("#vidStory").textContent = say(...story.narrative);
  $("#longPlay").ariaLabel = say("播放", "Play ") + title(key);
  long.ariaLabel = title(key);
  $("#vidDownload").href = "media/" + key + ".mp4";
  $("#vidDownload").download = names[key][1].toLowerCase().replaceAll(" ", "-") + ".mp4";
  $("#vidCode").onclick = () => {
    long.pause();
    selectModule(story.mod);
    $("#policy").scrollIntoView();
  };
  $("#chapters").replaceChildren(
    ...story.times.map((t, i) => {
      const b = button("", () => {
        long.currentTime = t;
        play(long);
      });
      b.innerHTML = "<span>" + stamp(t) + "</span>" + say(...story.labels[i]) + icon("play");
      return b;
    }),
  );
  $("#switch").replaceChildren(
    ...Object.keys(stories).map((name) => {
      const b = button(
        "",
        () => {
          selectLong(name);
          if (long.getBoundingClientRect().top < 0) long.scrollIntoView({ block: "center" });
        },
        current === name,
      );
      b.innerHTML =
        '<img loading="lazy" alt="" src="media/' +
        name +
        '.webp"><span>' +
        title(name) +
        "<small>" +
        duration(name) +
        "</small></span>";
      return b;
    }),
  );
  progress();
}
const cards = $("#cards");
function updateGallery() {
  $("#prevClips").disabled = cards.scrollLeft < 1;
  $("#nextClips").disabled = cards.scrollLeft + cards.clientWidth >= cards.scrollWidth - 1;
}
function slide(direction) {
  const step = cards.children[1].offsetLeft - cards.children[0].offsetLeft;
  const gap = step - cards.firstElementChild.offsetWidth;
  const count = Math.max(1, Math.floor((cards.clientWidth + gap + 2) / step));
  cards.scrollBy({ left: direction * count * step, behavior: reduced.matches ? "instant" : "smooth" });
}
$("#prevClips").onclick = () => slide(-1);
$("#nextClips").onclick = () => slide(1);
cards.addEventListener("scroll", updateGallery);
new ResizeObserver(updateGallery).observe(cards);
function gallery() {
  $("#prevClips").ariaLabel = say("上一组演示", "Previous videos");
  $("#nextClips").ariaLabel = say("下一组演示", "More videos");
  cards.replaceChildren(
    ...library.map((name) => {
      const b = button("", () => openFilm(name));
      b.innerHTML =
        '<div class="still"><img loading="lazy" src="media/' +
        name +
        '.webp" alt=""><i>' +
        icon("play") +
        "</i><time>" +
        duration(name) +
        "</time></div><strong>" +
        title(name) +
        "</strong>";
      return b;
    }),
  );
  updateGallery();
}
function highlight(source) {
  const code = $("#code");
  code.replaceChildren();
  const pattern =
    /(\b(?:def|from|import|return|if|else|for|in|not|or|and|break|None|True|False)\b|\b\d+(?:\.\d+)?\b)/gm;
  source.split(pattern).forEach((word, i) => {
    if (i % 2 === 0) code.append(document.createTextNode(word));
    else {
      const el = document.createElement("span");
      el.textContent = word;
      el.className = /^\d/.test(word) ? "digit" : "keyword";
      code.append(el);
    }
  });
}
function selectModule(i, auto = true) {
  active = i;
  const [, , key, offset, description, translation] = modules[i];
  $("#moduleNav").replaceChildren(
    ...modules.map(([a, b], k) => button(say(a, b), () => selectModule(k), i === k)),
  );
  const moduleFiles = ["run", "stones", "finish", "landing", "tour", "rangefinder"];
  $("#sourceFile").href =
    "https://github.com/linjiw/g1-code-as-policy/blob/main/g1nav/navigation/" + moduleFiles[i] + ".py";
  $("#explain").textContent = say(description, translation);
  highlight(DEMOS.examples[i]);
  if (snippet.dataset.key !== key) {
    linkVideo(snippet, key);
    snippet.onloadedmetadata = () => {
      snippet.currentTime = offset;
    };
    snippet.ontimeupdate = () => {
      if (snippet.currentTime > Math.min(offset + 6, snippet.duration - 0.08) && !snippet.paused)
        snippet.currentTime = offset;
    };
  }
  snippet.ariaLabel = title(key);
  if (auto && !reduced.matches) play(snippet);
  snippetIcon();
}
function snippetIcon() {
  $("#snippetPlay").innerHTML = icon(snippet.paused ? "play" : "pause");
  $("#snippetPlay").ariaLabel = snippet.paused
    ? say("播放动作", "Play movement")
    : say("暂停动作", "Pause movement");
}
snippet.onplay = () => {
  long.pause();
  snippetIcon();
};
snippet.onpause = snippetIcon;
$("#snippetPlay").onclick = () => (snippet.paused ? play(snippet) : snippet.pause());
new IntersectionObserver(
  ([entry]) => {
    if (!entry.isIntersecting) snippet.pause();
    else if (!player.open && !reduced.matches && long.paused) play(snippet);
  },
  { threshold: 0.3 },
).observe(snippet);
async function copyText(target, code) {
  let ok = false;
  try {
    await navigator.clipboard.writeText(code);
    ok = true;
  } catch {
    const area = document.createElement("textarea");
    area.value = code;
    document.body.append(area);
    area.select();
    ok = document.execCommand("copy");
    area.remove();
  }
  target.textContent = ok ? say("已复制", "Copied") : say("请选中代码复制", "Select and copy");
  setTimeout(() => {
    target.textContent = say("复制", "Copy");
  }, 1800);
}
$("#copy").onclick = () => copyText($("#copy"), DEMOS.examples[active]);
$("#copyRun").onclick = () => copyText($("#copyRun"), $("#launch").textContent);
function localize() {
  document.documentElement.lang = say("zh-CN", "en");
  staticText.forEach(([el, a, b]) => {
    el.textContent = say(a, b);
  });
  $("#language").textContent = say("EN", "中");
  $("#menu").ariaLabel = say("导航菜单", "Navigation menu");
  $("#language").ariaLabel = say("English", "中文");
  $("#dismiss").ariaLabel = say("关闭视频", "Close video");
  heroState();
  selectLong(current);
  gallery();
  selectModule(active, false);
}
const menu = $("#menu");
function toggleMenu(show) {
  menu.setAttribute("aria-expanded", String(show));
  $(".links").classList.toggle("expanded", show);
}
menu.onclick = () => toggleMenu(menu.getAttribute("aria-expanded") !== "true");
document.addEventListener("click", (e) => {
  if (!menu.contains(e.target)) toggleMenu(false);
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && menu.getAttribute("aria-expanded") === "true") {
    toggleMenu(false);
    menu.focus();
  }
});
$("#language").onclick = () => {
  english = !english;
  localize();
};
localize();
