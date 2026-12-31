"use strict";
const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
let english = false;
const subtitles = URL.createObjectURL(new Blob([DEMOS.captions], { type: "text/vtt" }));
const say = (cn, en) => (english ? en : cn);
const icon = (key) => '<svg aria-hidden="true"><use href="#' + key + '"/></svg>';
const names = {
  tour: ["三站连续导航", "Three destinations"],
  chain: ["穿越长通道", "The long corridor"],
  gem: ["灾后通道", "Disaster response"],
  maze: ["随机双室", "Unseen layout"],
  office: ["办公隔间", "Office partitions"],
  slalom: ["连续绕桩", "Slalom"],
  rocks: ["碎石落脚", "Rubble field"],
  duck: ["低姿过梁", "Under the beam"],
  jump: ["连续跨槛", "Double threshold"],
  wbp: ["跨槛与低姿", "Jump and duck"],
  sprint: ["直线加速", "Peak speed"],
  bend: ["高速急弯", "The tight turn"],
};
const library = [
  "sprint",
  "bend",
  "rocks",
  "jump",
  "duck",
  "wbp",
  "tour",
  "chain",
  "gem",
  "maze",
  "office",
  "slalom",
];
const stories = {
  tour: {
    narrative: [
      "从右侧房间出发，穿门折返，再穿过低梁。三段路径共用一次启动，全程没有重置。",
      "Cross the doorway, double back and duck under a beam. All three legs share one start, without a reset.",
    ],
    times: [0, 9.56, 31.2],
    labels: [
      ["前往第一站", "Approach the first goal"],
      ["穿过窄门", "Thread the doorway"],
      ["折返与低梁", "Return under the beam"],
    ],
    mod: 4,
  },
  chain: {
    narrative: [
      "一路穿过多道低梁和狭窄通道。机器人随净空调整高度，在出口恢复直立。",
      "Follow a sequence of low beams and tight passages. G1 lowers its body and rises as the available headroom changes.",
    ],
    times: [0, 10.6, 24],
    labels: [
      ["起步", "Set off"],
      ["低姿前进", "Stay low"],
      ["走向出口", "Approach the exit"],
    ],
    mod: 2,
  },
  gem: {
    narrative: [
      "在散落的障碍之间寻找通路。观察 G1 在跨越前压低重心，落地后重新选择行进方向。",
      "Find a passage through scattered obstacles. Look for the dip before takeoff and a change of heading after landing.",
    ],
    times: [0, 8.1, 17],
    labels: [
      ["进入现场", "Enter the scene"],
      ["起跳与落地", "Takeoff and landing"],
      ["继续绕障", "Steer around debris"],
    ],
    mod: 3,
  },
};
const modules = [
  [
    "急弯",
    "Turning",
    "bend",
    0,
    "弯道越急，允许的速度越低。示例用侧向加速度预算换算限速。",
    "Tighter bends call for less speed. This example converts a lateral acceleration budget to a speed limit.",
  ],
  [
    "碎石",
    "Footholds",
    "rocks",
    8.2,
    "给脚底留出安全余量，剔除距离边缘太近的候选点。",
    "Check the whole footprint. Discard candidates too close to the supporting edge.",
  ],
  [
    "低梁",
    "Clearance",
    "duck",
    6.3,
    "根据梁底高度选姿态。如果最低姿态依然太高，示例会报告无法通行。",
    "Choose a posture under a beam. Reject a gap if even the lowest posture cannot fit.",
  ],
  [
    "跨槛",
    "Flight",
    "jump",
    5.9,
    "在障碍的两个边缘检查简化抛物线的高度，估计能否越过。",
    "Check a simplified parabolic arc at both edges of an obstacle.",
  ],
  [
    "连续导航",
    "Waypoints",
    "tour",
    7.5,
    "只检查下一个目标。按顺序到齐所有途经点，才算完成路线。",
    "Advance only when the next destination is reached. Each waypoint must be visited in order.",
  ],
  [
    "感知",
    "Perception",
    "slalom",
    6,
    "在对齐的传感器方向中，保留最近的有效距离。测量缺失时返回空值。",
    "Take the nearest valid range in each aligned direction. Missing measurements return an empty value.",
  ],
];
let current = "tour",
  group = 0,
  active = 0,
  split = "all",
  playing = "";
const title = (key) => say(...names[key]);
const stamp = (s) =>
  String(Math.floor(s / 60)).padStart(2, "0") + ":" + String(Math.floor(s % 60)).padStart(2, "0");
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
  $("#filmMeta").textContent = trailer
    ? "01:00   /   G1 Navigation"
    : DEMOS.clips[id][0] + "   /   " + DEMOS.clips[id][1].toFixed(2) + " s";
  film.replaceChildren();
  film.poster = "media/" + (trailer ? "cover" : key) + ".webp";
  film.src = "media/" + key + ".mp4";
  if (trailer) {
    const track = document.createElement("track");
    Object.assign(track, { kind: "subtitles", label: "中文", srclang: "zh", src: subtitles });
    film.append(track);
  }
  $("#saveFilm").href = film.src;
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
  $("#longPlay").hidden = true;
};
long.onended = () => {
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
    $("#longPlay").hidden = false;
    linkVideo(long, key);
  }
  current = key;
  const [suite, duration, dist] = DEMOS.clips[key];
  $("#vidInfo").textContent = duration.toFixed(2) + " s    /    " + dist.toFixed(2) + " m";
  $("#vidTitle").textContent = title(key);
  $("#vidStory").textContent = say(...story.narrative);
  $("#longPlay").ariaLabel = say("播放", "Play ") + title(key);
  long.ariaLabel = title(key);
  $("#vidDownload").href = "media/" + key + ".mp4";
  $("#vidCode").onclick = () => {
    selectModule(story.mod, false);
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
      const b = button("", () => selectLong(name), current === name);
      b.innerHTML =
        '<img loading="lazy" alt="" src="media/' +
        name +
        '.webp"><span>' +
        title(name) +
        "<small>" +
        DEMOS.clips[name][0] +
        "</small></span>";
      return b;
    }),
  );
  progress();
}
function gallery() {
  const groups = [library, library.slice(0, 2), library.slice(2, 6), library.slice(6)];
  const choices = [
    ["全部", "All"],
    ["速度", "Speed"],
    ["跨障", "Terrain"],
    ["房间", "Rooms"],
  ];
  $("#filters").replaceChildren(
    ...choices.map((opt, i) =>
      button(
        say(...opt),
        () => {
          group = i;
          gallery();
        },
        group === i,
      ),
    ),
  );
  $("#cards").replaceChildren(
    ...groups[group].map((name) => {
      const [suite, dur] = DEMOS.clips[name];
      const b = button("", () => openFilm(name));
      b.innerHTML =
        '<div class="still"><img loading="lazy" src="media/' +
        name +
        '.webp" alt=""><i>' +
        icon("play") +
        "</i><time>" +
        dur.toFixed(2) +
        " s</time></div><strong>" +
        title(name) +
        "</strong><small>" +
        suite +
        "</small>";
      return b;
    }),
  );
}
function highlight(source) {
  const code = $("#code");
  code.replaceChildren();
  const pattern =
    /(""".*?"""|"[^"]*"|#.*$|\b(?:def|from|import|return|if|else|for|in|not|or|and|raise|None|True)\b|\b\d+(?:\.\d+)?\b)/gm;
  source.split(pattern).forEach((word, i) => {
    if (i % 2 === 0) code.append(document.createTextNode(word));
    else {
      const el = document.createElement("span");
      el.textContent = word;
      el.className = /^["#]/.test(word) ? "comment" : /^\d/.test(word) ? "digit" : "keyword";
      code.append(el);
    }
  });
}
function selectModule(i, auto = true) {
  active = i;
  const [cn, en, key, offset, description, translation] = modules[i];
  $("#moduleNav").replaceChildren(
    ...modules.map(([a, b], k) => button(say(a, b), () => selectModule(k), i === k)),
  );
  const moduleFiles = ["run", "stones", "finish", "landing", "tour", "rangefinder"];
  $("#sourceFile").href =
    "https://github.com/linjiw/g1-code-as-policy/blob/main/g1nav/navigation/" + moduleFiles[i] + ".py";
  $("#moduleInfo").textContent = say(
    cn + "相关模块 · " + DEMOS.lines[i] + " 行",
    en + " module · " + DEMOS.lines[i] + " lines",
  );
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
function results() {
  $("#splits").replaceChildren(
    ...["all", "test", "dev"].map((k) =>
      button(
        k === "all" ? say("主测", "Main") : k,
        () => {
          split = k;
          results();
        },
        split === k,
      ),
    ),
  );
  const list = Object.entries(DEMOS.stats)
    .sort(([a], [b]) => a.localeCompare(b, "en"))
    .map(([name, values]) => [name, ...values[split]]);
  const pass = ([, n, ok]) => ok * 100 >= n * 99;
  const count = list.filter(pass).length;
  const trials = list.reduce((n, r) => n + r[1], 0);
  $("#total").textContent = say(
    count + " / " + list.length + " 组达标　·　" + trials + " 条任务",
    count + " / " + list.length + " suites at target   ·   " + trials + " trials",
  );
  const rows = list.filter((r) => !$("#onlyMiss").checked || !pass(r));
  const html = [];
  const half = Math.ceil(rows.length / 2);
  for (const table of [rows.slice(0, half), rows.slice(half)]) {
    const tr = table
      .map((r) => {
        const [key, n, ok, reach, clean] = r;
        const rate = ((ok / n) * 100).toFixed(2);
        return (
          '<tr class="' +
          (pass(r) ? "" : "below") +
          '"><th scope="row">' +
          key +
          "</th><td>" +
          ok +
          "/" +
          n +
          "</td><td>" +
          reach +
          "</td><td>" +
          (clean ?? "—") +
          "</td><td>" +
          rate +
          "%</td></tr>"
        );
      })
      .join("");
    html.push(
      '<div class="scroll"><table><thead><tr>' +
        say("任务组,成功/总数,到达,低接触,成功率", "Suite,Pass/N,Reached,Clean,Rate")
          .split(",")
          .map((h) => "<th>" + h + "</th>")
          .join("") +
        "</tr></thead><tbody>" +
        tr +
        "</tbody></table></div>",
    );
  }
  $("#tables").innerHTML = html.join("");
}
$("#onlyMiss").onchange = results;
function localize() {
  document.documentElement.lang = say("zh-CN", "en");
  staticText.forEach(([el, a, b]) => {
    el.textContent = say(a, b);
  });
  $("#language").textContent = say("EN", "中");
  $("#menu").ariaLabel = say("导航菜单", "Navigation menu");
  $(".down").ariaLabel = say("下载短片", "Download film");
  $("#language").ariaLabel = say("English", "中文");
  $("#dismiss").ariaLabel = say("关闭视频", "Close video");
  heroState();
  selectLong(current);
  gallery();
  selectModule(active, false);
  results();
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
