"use strict";

const names = {
  "cap-shape": "Hình dạng mũ",
  "cap-surface": "Bề mặt mũ",
  "cap-color": "Màu mũ",
  bruises: "Vết bầm",
  odor: "Mùi",
  "gill-attachment": "Kiểu gắn mang",
  "gill-spacing": "Khoảng cách giữa các mang",
  "gill-size": "Kích thước mang",
  "gill-color": "Màu mang",
  "stalk-shape": "Hình dạng cuống",
  "stalk-root": "Gốc cuống",
  "stalk-surface-above-ring": "Bề mặt cuống trên vòng",
  "stalk-surface-below-ring": "Bề mặt cuống dưới vòng",
  "stalk-color-above-ring": "Màu cuống trên vòng",
  "stalk-color-below-ring": "Màu cuống dưới vòng",
  "veil-color": "Màu màng che",
  "ring-number": "Số vòng cuống",
  "ring-type": "Loại vòng cuống",
  "spore-print-color": "Màu vết in bào tử",
  population: "Kiểu mọc",
  habitat: "Môi trường sống",
};

const translations = {
  "cap-shape": {
    b: "Hình chuông", c: "Hình nón", x: "Lồi", f: "Phẳng", k: "Có núm", s: "Lõm",
  },
  odor: {
    a: "Hạnh nhân", l: "Hồi", c: "Creosote", y: "Tanh", f: "Hôi",
    m: "Mốc", n: "Không mùi", p: "Hăng", s: "Cay",
  },
  "gill-color": {
    k: "Đen", n: "Nâu", b: "Vàng nhạt", h: "Nâu sô-cô-la", g: "Xám",
    r: "Xanh lá", o: "Cam", p: "Hồng", u: "Tím", e: "Đỏ", w: "Trắng", y: "Vàng",
  },
  "stalk-shape": { e: "Phình", t: "Thuôn" },
};

const labelNames = {
  e: "Ăn được theo UCI",
  p: "Nhóm cần tránh theo UCI",
};

const textNumber = new Intl.NumberFormat("vi-VN");
const textPercent = new Intl.NumberFormat("vi-VN", {
  style: "percent",
  maximumFractionDigits: 2,
});

function element(id) {
  return document.getElementById(id);
}

function makeAttribute(name, code, expanded) {
  const entry = document.createElement("div");
  if (!expanded) entry.className = "attribute";

  const term = document.createElement("dt");
  term.textContent = names[name] ?? name;
  const value = document.createElement("dd");
  const displayValue = code === "?" ? "Chưa ghi nhận" : translations[name]?.[code];

  if (displayValue) {
    const readable = document.createElement("span");
    readable.textContent = displayValue;
    value.append(readable);
  }
  const rawCode = document.createElement("code");
  rawCode.textContent = code;
  value.append(rawCode);
  entry.append(term, value);
  return entry;
}

function init() {
  const data = window.demoData;
  const disabledMessage = element("error");
  const submit = element("predict-button");
  if (!data?.samples.length || !data.trees.length) {
    disabledMessage.textContent = "Mở trang từ thư mục web_demo để nạp tệp mô hình đi kèm.";
    disabledMessage.hidden = false;
    submit.disabled = true;
    element("sample-form").querySelector("button").disabled = true;
    return;
  }

  const predict = createForestPredictor(data);
  const input = element("sample-input");
  const sampleForm = element("sample-form");
  const presets = element("presets");
  const prediction = element("prediction");
  const waiting = element("waiting");
  const fields = ["cap-shape", "odor", "gill-color", "stalk-shape"];
  const samplesShown = data.samples.length;
  input.max = samplesShown;

  element("sample-count").textContent = textNumber.format(samplesShown) + " mẫu";
  element("feature-summary").textContent = "Xem đủ " + data.features.length + " thuộc tính";
  element("accuracy").textContent = textPercent.format(data.accuracy);
  element("false-positive").textContent = textNumber.format(data.fp);
  element("metric-scope").textContent = "Trên " + textNumber.format(samplesShown) + " mẫu kiểm thử UCI.";

  function showSample(number) {
    input.value = number;
    const sample = data.samples[number - 1];
    const values = sample.slice(1);

    element("current-sample").textContent = "Mẫu " + textNumber.format(number);
    element("feature-grid").replaceChildren(...fields.map((name) =>
      makeAttribute(name, values[data.features.indexOf(name)], false),
    ));
    element("feature-list").replaceChildren(...data.features.map((name, index) =>
      makeAttribute(name, values[index], true),
    ));
    for (const preset of presets.children) {
      preset.setAttribute("aria-pressed", String(Number(preset.dataset.row) === number));
    }
    prediction.hidden = true;
    waiting.hidden = false;
    return sample;
  }

  function chosenRow() {
    if (input.checkValidity()) {
      disabledMessage.hidden = true;
      return input.valueAsNumber;
    }
    disabledMessage.textContent = "Nhập số nguyên từ 1 đến " + textNumber.format(samplesShown) + ".";
    disabledMessage.hidden = false;
    prediction.hidden = true;
    waiting.hidden = false;
    input.focus();
    return null;
  }

  for (const label of ["p", "e"]) {
    const number = data.samples.findIndex((sample) => sample[0] === label) + 1;
    if (number === 0) continue;

    const button = document.createElement("button");
    button.type = "button";
    button.className = "preset";
    button.textContent = "Mẫu " + textNumber.format(number);
    button.dataset.row = number;
    button.addEventListener("click", () => {
      disabledMessage.hidden = true;
      showSample(number);
    });
    presets.append(button);
  }

  sampleForm.noValidate = true;
  sampleForm.addEventListener("submit", (event) => {
    event.preventDefault();
    const number = chosenRow();
    if (number !== null) showSample(number);
  });

  submit.addEventListener("click", () => {
    const number = chosenRow();
    if (number === null) return;

    const [actual, ...values] = showSample(number);
    const result = predict(values);
    const match = result.label === actual;
    const status = element("match-status");
    status.textContent = match ? "Khớp với nhãn UCI" : "Khác nhãn UCI";
    status.dataset.match = match;

    element("predicted-code").textContent = result.label;
    element("predicted-name").textContent = labelNames[result.label];
    element("actual-code").textContent = actual;
    element("actual-name").textContent = labelNames[actual];
    element("scores").textContent = "Điểm mô hình · p " + textPercent.format(result.p)
      + " · e " + textPercent.format(result.e);
    element("score-track").firstElementChild.style.width = (100 * result.p) + "%";
    prediction.hidden = false;
    waiting.hidden = true;
    if (window.matchMedia("(max-width: 48rem)").matches) {
      element("result-heading").scrollIntoView({ block: "start" });
    }
  });

  showSample(1);
}

init();
