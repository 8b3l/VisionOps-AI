import { renderScene } from "./scene.js";
const $ = (id) => document.getElementById(id);
const token = document.querySelector('meta[name="visionops"]').content;
const text = (id, value) => {
  if ($(id).textContent !== String(value)) $(id).textContent = value;
};
const node = (tag, cls, value) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (value !== undefined) n.textContent = value;
  return n;
};
const kinds = {
  CROSS: ["عبور", "blue", "arrow"],
  ENTER: ["دخول المنطقة", "teal", "next"],
  EXIT: ["خروج من المنطقة", "gray", "next"],
  ALERT: ["تنبيه منطقة", "amber", "bell"],
  LOST: ["فقد المسار", "gray", "off"],
  PPE_REVIEW: ["مراجعة معدات", "purple", "hat"],
};
const ppe = {
  present: ["مرصود", "teal"],
  missing: ["دليل غياب", "amber"],
  unknown: ["غير محسوم", "gray"],
  conflict: ["متعارض", "purple"],
};
const labels = {
  idle: "متوقف",
  starting: "جارٍ التشغيل",
  live: "مباشر",
  stalled: "الصورة متأخرة",
  stopping: "جارٍ الإيقاف",
  stopped: "أُوقفت الجلسة",
  completed: "اكتملت الجلسة",
  error: "تعذّر التشغيل",
};
const stages = {
  launch: "نبدأ تشغيل برنامج الكاميرا.",
  opencv: "نحمّل OpenCV ومكتبات معالجة الصور.",
  weights: "نبحث عن ملف النموذج ppe_v3.onnx وتقرير التصدير.",
  ultralytics: "نحمّل مكتبات YOLO والتتبّع.",
  model: "نجهّز نموذج معدات الوقاية.",
  camera_0: "نفتح الكاميرا 0 وننتظر أول صورة منها.",
  warmup_1: "وصلت صورة من الكاميرا. نهيّئ النموذج 1 من 3.",
  warmup_2: "نهيّئ النموذج 2 من 3.",
  warmup_3: "نهيّئ النموذج 3 من 3.",
  stream: "البث المباشر",
};
const errors = {
  weight:
    "تعذّر العثور على وزن V3. تحقق من وجود ppe_v3.onnx وbenchmark.json معًا في مجلد ppe_bench داخل outputs.",
  camera: "تعذّرت قراءة الكاميرا. أغلق أي تطبيق يستخدمها وتحقق من إذن الكاميرا.",
  deps: "تحقق من بيئة الكاميرا .venv ومكتباتها. راجع اسم المكتبة في التيرمينال.",
  database: "توقفت الجلسة لتعذّر حفظ الأحداث. راجع اتصال قاعدة البيانات وسجل JSONL.",
  disk: "تعذّر حفظ الملخص على القرص. تحقق من المساحة وصلاحية الكتابة.",
  timeout: "انتهت مهلة الانتظار. راجع آخر مرحلة ظاهرة في التيرمينال.",
  worker: "تعذّر تشغيل المصدر. راجع رسالة الخطأ في التيرمينال ثم أعد المحاولة.",
};
const active = (s) => ["starting", "live", "stalled", "stopping"].includes(s?.status);
const ended = (s) => ["completed", "stopped", "error"].includes(s?.status);
const time = (n) =>
  String(Math.floor(n / 60)).padStart(2, "0") + ":" + String(Math.floor(n % 60)).padStart(2, "0");
let ws,
  session = "",
  cursor = 0,
  events = new Map(),
  state = null,
  online = false,
  busy = false;
let retry = 0,
  timer,
  hold = 0,
  awaiting = false,
  lastPacket = 0,
  proof = null,
  checks = [],
  repeated = 0,
  test = null;
let verifying = "",
  lastView = "",
  lastTracks = "",
  previousStatus = "";
function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS(svg.namespaceURI, "use");
  use.setAttribute("href", "#" + name);
  svg.append(use);
  return svg;
}
function notice(message = "", ok = false) {
  text("notice", message);
  $("notice").hidden = !message;
  $("notice").classList.toggle("good", ok);
}
function syncLabel(value, ok = false) {
  text("sync", value);
  $("sync").classList.toggle("ok", ok);
}
function details(e) {
  if (e.kind === "CROSS")
    return e.direction === "L2R" ? "من اليسار إلى اليمين" : "من اليمين إلى اليسار";
  if (e.kind === "ENTER") return "بدء الزيارة";
  if (e.kind === "PPE_REVIEW")
    return (e.part === "helmet" ? "خوذة" : "سترة") + " · " + e.seconds.toFixed(1) + " ث";
  return "بقاء " + e.dwell_s.toFixed(1) + " ث";
}
function renderEvents() {
  const list = $("list"),
    filter = $("kind").value,
    oldTop = list.scrollTop,
    oldHeight = list.scrollHeight;
  const shown = [...events.values()].filter((e) => !filter || filter === e.kind).reverse();
  list.replaceChildren();
  text("total", events.size);
  if (!shown.length) {
    const blank = node("div", "empty");
    blank.append(
      icon("wave"),
      node("b", "", filter ? "لا توجد نتائج مطابقة" : "لم تُسجَّل أحداث بعد"),
      node("span", "", filter ? "جرّب اختيار كل الأحداث." : "ستظهر حركات العبور والتنبيهات هنا."),
    );
    list.append(blank);
    return;
  }
  const frag = document.createDocumentFragment();
  for (const e of shown) {
    const [name, color, symbol] = kinds[e.kind],
      row = node("div", "entry " + color);
    row.dataset.id = e.id;
    const badge = node("div", "ic" + (e.kind === "EXIT" ? " reverse" : ""));
    badge.append(icon(symbol));
    const caption = node("div");
    caption.append(
      node("strong", "", name),
      node("small", "", "مسار " + e.track_id + " · " + details(e)),
    );
    const when = node("time", "", time(e.elapsed_s));
    when.dir = "ltr";
    when.title = e.utc + " · Frame " + e.frame_id + " · Event " + e.id;
    row.append(badge, caption, when);
    frag.append(row);
  }
  list.append(frag);
  list.scrollTop = oldTop > 10 ? oldTop + list.scrollHeight - oldHeight : 0;
}
function renderTracks(tracks, message) {
  const k = JSON.stringify([
    message,
    tracks.map((t) => [t.id, t.helmet, t.vest, t.dwell?.toFixed(1)]),
  ]);
  if (k === lastTracks) return;
  lastTracks = k;
  const tb = $("tracks");
  tb.replaceChildren();
  if (!tracks.length) {
    const row = node("tr"),
      cell = node("td", "", message);
    cell.colSpan = 5;
    row.append(cell);
    tb.append(row);
    return;
  }
  for (const p of tracks) {
    const row = node("tr"),
      id = node("td", "mono", "#" + p.id);
    id.dir = "ltr";
    id.style.textAlign = "right";
    row.append(id);
    for (const value of [p.helmet, p.vest]) {
      const cell = node("td"),
        [name, tone] = ppe[value] || ppe.unknown;
      cell.append(node("span", "state " + tone, name));
      row.append(cell);
    }
    row.append(
      node("td", "", p.dwell === null ? "خارج المنطقة" : "داخل المنطقة"),
      node("td", "", p.dwell === null ? "—" : p.dwell.toFixed(1) + " ث"),
    );
    tb.append(row);
  }
}
function buttons() {
  const on = active(state),
    live = state?.status === "live";
  for (const key of ["start", "demo", "settings"]) {
    $(key).hidden = on;
    $(key).disabled = !online || busy;
  }
  $("end").hidden = !on;
  $("end").disabled = busy || state?.status === "stopping";
  $("interrupt").hidden = !on;
  $("interrupt").disabled = !live || !online || busy || awaiting || !!test || !!verifying;
  $("save").disabled = !(state?.session && ended(state) && online && !verifying);
}
function render() {
  buttons();
  const s = state,
    live = online && s?.status === "live",
    demo = s?.source === "demo",
    playing = active(s);
  const status = online ? s?.status || "idle" : "offline";
  const title = status === "offline" ? "غير متصل" : live && demo ? "محاكاة" : labels[status];
  const tracks = live ? s.tracks : [];
  text("feedTitle", !s?.session ? "معاينة المصدر" : demo ? "محاكاة مسارات" : "الكاميرا 0");
  text("status", title);
  $("status").className =
    "pill " +
    (live ? (demo ? "sim" : "on") : ["offline", "error", "stalled"].includes(status) ? "warn" : "");
  text("peopleCount", live ? tracks.length : "—");
  text(
    "zoneCount",
    live
      ? "داخل المنطقة " + tracks.filter((p) => p.dwell !== null).length
      : ended(s)
        ? "الذروة " + s.peak
        : status === "offline"
          ? "غير متصل"
          : "بانتظار البث",
  );
  text("crossings", s?.counts.CROSS || 0);
  text("alerts", s?.counts.ALERT || 0);
  text("reviews", s?.counts.PPE_REVIEW || 0);
  text("directions", "← " + (s?.crossings.R2L || 0) + "   " + (s?.crossings.L2R || 0) + " →");
  text("clock", time(s?.elapsed || 0) + (s?.limit ? " / " + time(s.limit) : ""));
  $("progress").style.width = (s?.limit ? Math.min(100, (100 * s.elapsed) / s.limit) : 0) + "%";
  text(
    "rate",
    live
      ? demo
        ? "SIM · 10 Hz"
        : s.fps.toFixed(1) + " FPS"
      : ended(s) && !demo && s.mean_fps
        ? s.mean_fps.toFixed(1) + " AVG FPS"
        : "— FPS",
  );
  $("mode").hidden = !live;
  text("mode", demo ? "بيانات محاكاة" : s?.preview ? "بث محلي" : "مخطط المسارات");
  text("model", demo ? "SIM · V10 rules" : s?.model || "PPE V3 · ONNX · 640");
  text("sid", s?.session || "");
  text(
    "intro",
    playing
      ? demo
        ? "أحداث تجريبية معزولة عن سجل الكاميرا. جرّب اختبار الانقطاع."
        : "اعبر خط المنتصف ثم ابقَ داخل المستطيل 3 ثوانٍ."
      : ended(s)
        ? "راجع أحداث الجلسة أو نزّل تقريرها قبل بدء جلسة جديدة."
        : "ابدأ محاكاة لمدة 24 ثانية أو شغّل كاميرا الجهاز.",
  );
  $("placeholder").hidden = live;
  const stopped = s?.reason === "no_viewer";
  if (!live) {
    text("caption", status === "idle" ? "الكاميرا متوقفة" : title);
    text(
      "hint",
      status === "offline"
        ? "نحاول إعادة الاتصال واسترجاع الأحداث."
        : status === "starting"
          ? demo
            ? "نجهّز بيانات التجربة."
            : stages[s.stage] || "نجهّز الكاميرا."
          : status === "stalled"
            ? "لا توجد صورة حديثة من الكاميرا."
            : status === "error"
              ? (errors[s.error] || errors.worker) + (s.stage ? " (" + s.stage + ")" : "")
              : stopped
                ? "توقفت الكاميرا بعد غياب اللوحة 25 ثانية."
                : ended(s)
                  ? "سُجّل " + s.total + " حدثًا خلال " + time(s.elapsed) + " من الجلسة."
                  : status === "stopping"
                    ? "نحفظ الملخص ونغلق المصدر."
                    : "تبدأ المعاينة عند اختيار مصدر للبث.",
    );
  }
  const view = [s?.session, s?.frame, status].join("/");
  if (lastView !== view) {
    renderScene(s, live);
    lastView = view;
  }
  renderTracks(
    tracks,
    live
      ? "لا يوجد مسار ظاهر في الصورة الحالية."
      : ended(s)
        ? "انتهت القراءة المباشرة. تبقى الأحداث في سجل الجلسة."
        : "تظهر حالة الخوذة والسترة هنا أثناء البث.",
  );
}
function verifyLog() {
  if (verifying || !session || events.size !== state.total) return;
  const key = session,
    until = cursor,
    ids = new Map(events);
  verifying = key;
  buttons();
  syncLabel("جارٍ مطابقة السجل");
  (async () => {
    let after = 0;
    const copy = new Map();
    do {
      const res = await fetch("/live/log?limit=250&after_id=" + after, { cache: "no-store" });
      if (!res.ok) throw Error();
      const page = await res.json();
      if (page.session !== key) return;
      for (const row of page.items) if (row.id <= until) copy.set(row.id, row);
      after = page.next_after;
    } while (after !== null && after < until);
    if (session !== key) return;
    const same =
      copy.size === ids.size &&
      [...ids].every(([id, row]) => {
        const saved = copy.get(id);
        return (
          saved &&
          Object.keys(saved).length === Object.keys(row).length &&
          Object.keys(row).every((k) => row[k] === saved[k])
        );
      });
    proof = { matched: same, events: copy.size, through_id: until };
    if (!same) notice("اختلف السجل عن الأحداث المعروضة. أعد تحميل الصفحة للتحقق.");
    syncLabel(same ? "تطابق " + copy.size + " من " + ids.size + " مع API" : "اختلاف في السجل", same);
  })()
    .catch(() => {
      if (key === session) syncLabel("تعذّر التحقق");
    })
    .finally(() => {
      if (verifying === key) {
        verifying = "";
        buttons();
      }
      if (session === key && ended(state) && until !== cursor) verifyLog();
    });
}
function accept({ state: s, items, reset }) {
  const changed = reset || s.session !== session;
  if (changed) {
    events.clear();
    cursor = 0;
    session = s.session;
    proof = null;
    checks = [];
    repeated = 0;
    previousStatus = "";
    test = null;
    awaiting = false;
    verifying = "";
    $("kind").value = "";
    notice();
    $("list").scrollTop = 0;
  }
  state = s;
  for (const row of items) {
    if (row.session !== session || row.camera !== 0) continue;
    if (events.has(row.id)) {
      repeated++;
      continue;
    }
    events.set(row.id, row);
    cursor = Math.max(cursor, row.id);
  }
  if (changed || items.length || !$("list").firstChild) renderEvents();
  const caught = events.size === s.total && cursor === s.last_id;
  if (!s.session) syncLabel("بانتظار الجلسة");
  else if (!caught) syncLabel("استرجاع " + events.size + " من " + s.total);
  else if (!verifying && (!proof || proof.through_id !== cursor))
    syncLabel("تمت المزامنة · " + events.size, true);
  const reconnected = awaiting && caught;
  if (reconnected) {
    awaiting = false;
    if (test && test.session === session) {
      const received = [...events.keys()].filter((id) => id > test.id).length;
      checks.push({
        after_id: test.id,
        received,
        seconds: Math.round((Date.now() - test.start) / 100) / 10,
      });
      notice(
        "عاد الاتصال. " +
          (received
            ? "عدد الأحداث المسترجعة بعد الانقطاع " + received + "."
            : "لم يقع حدث جديد أثناء الانقطاع."),
        true,
      );
      test = null;
    } else notice("عاد الاتصال وتزامن السجل.", true);
  }
  if (s.status === "error") notice(errors[s.error] || errors.worker);
  const final = ended(s) && previousStatus !== s.status;
  if (caught) previousStatus = s.status;
  if ((final || reconnected) && caught && s.session) verifyLog();
  render();
}
function connect() {
  clearTimeout(timer);
  const url = new URL("/live/ws", location.href);
  url.protocol = "ws:";
  url.search = new URLSearchParams({ session, after: cursor });
  const client = new WebSocket(url);
  ws = client;
  client.onmessage = (e) => {
    if (ws !== client) return;
    online = true;
    retry = 0;
    lastPacket = Date.now();
    text("socket", "متصل بالخادم");
    $("socket").classList.add("online");
    accept(JSON.parse(e.data));
  };
  client.onclose = () => {
    if (ws !== client) return;
    online = false;
    awaiting = !!session;
    text("socket", "إعادة الاتصال");
    $("socket").classList.remove("online");
    if (!test) notice("انقطع اتصال الصفحة. نحاول العودة تلقائيًا.");
    render();
    const pause = Math.max(hold - Date.now(), Math.min(5000, 400 * 2 ** retry++));
    timer = setTimeout(connect, pause);
  };
  client.onerror = () => client.close();
}
setInterval(() => {
  if (online && Date.now() - lastPacket > 7500) ws.close();
  if (test && hold > Date.now())
    notice(
      "اختبار الانقطاع جارٍ. يستمر المصدر وسنعود خلال " +
        Math.ceil((hold - Date.now()) / 1000) +
        " ثوانٍ.",
    );
}, 300);
$("interrupt").onclick = () => {
  if (!online || test) return;
  test = { session, id: cursor, start: Date.now() };
  hold = Date.now() + 5000;
  buttons();
  ws.close(1000, "reconnect exercise");
};
async function action(path, body) {
  if (busy) return;
  busy = true;
  buttons();
  notice();
  try {
    const response = await fetch("/live/" + path, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-VisionOps": token },
      body: JSON.stringify(body),
    });
    if (!response.ok) {
      notice(
        response.status === 403
          ? "أعد تحميل الصفحة بعد إعادة تشغيل الخادم."
          : response.status === 409
            ? "تغيّرت الجلسة. تحقق من حالة البث."
            : "لم يبدأ الأمر. راجع التيرمينال.",
      );
    }
  } catch {
    notice("تعذّر الوصول إلى الخادم. تحقق من التيرمينال.");
  } finally {
    setTimeout(() => {
      busy = false;
      buttons();
    }, 350);
  }
}
$("demo").onclick = () => action("start", { mode: "demo" });
$("start").onclick = () =>
  action("start", {
    mode: "camera",
    seconds: Number($("duration").value),
    preview: $("preview").checked,
  });
$("end").onclick = () => action("stop", { session });
$("settings").onclick = () => $("options").showModal();
$("learn").onclick = () => $("guide").showModal();
$("kind").onchange = () => {
  $("list").scrollTop = 0;
  renderEvents();
};
$("save").onclick = async () => {
  try {
    const result = await fetch("/live/report", { cache: "no-store" });
    if (!result.ok) throw Error();
    const data = await result.json();
    if (data.session !== session || !ended(data)) throw Error();
    data.browser = {
      displayed: events.size,
      duplicate_deliveries: repeated,
      interruption_tests: checks,
      api: proof,
    };
    const link = node("a");
    link.href = URL.createObjectURL(
      new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }),
    );
    link.download = session + ".json";
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(link.href), 3000);
  } catch {
    notice("تعذّر تنزيل التقرير. تأكد أن الجلسة نفسها لا تزال مفتوحة.");
  }
};
const quiz = $("quiz");
quiz.append(node("strong", "", "آخر حدث وصلك رقمه 42. ماذا يطلب المتصفح بعد العودة؟"));
const feedback = node("p");
["كل الأحداث بدءًا من 42", "الأحداث بعد 42 لنفس الجلسة", "الإطارات التي فاتته من الكاميرا"].forEach(
  (a, i) => {
    const button = node("button", "", a);
    quiz.append(button);
    button.onclick = () => {
      quiz.querySelectorAll("button").forEach((b) => (b.className = ""));
      button.className = i === 1 ? "correct" : "wrong";
      feedback.textContent = [
        "خطأ. وصل 42 بالفعل. نطلب الأحدث فقط، وقد تكون هناك فجوات في ترقيم الأحداث.",
        "صحيح. يرسل المتصفح رقم الجلسة وآخر حدث استلمه كي يسترجع الأحداث الأحدث دون تكرار.",
        "خطأ. يحتفظ الخادم بالأحداث ويعرض أحدث صورة فقط. لا يخزن تسجيلًا للفيديو.",
      ][i];
    };
  },
);
quiz.append(feedback);
renderEvents();
render();
connect();
