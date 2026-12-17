const factors = {
  electricity: 0.71,
  diesel: 2.68,
  transport: 12,
};

const numberFormat = new Intl.NumberFormat("en-IN", { maximumFractionDigits: 0 });
const oneDecimalFormat = new Intl.NumberFormat("en-IN", { maximumFractionDigits: 1 });
let campusRows = [];
let recentRows = [];
let sourceTotals = { electricity: 0, diesel: 0, transport: 0 };

function formatNumber(value) {
  return numberFormat.format(Math.round(value));
}

function formatShort(value) {
  return oneDecimalFormat.format(value);
}

function sourceBreakdown(row) {
  return {
    electricity: row.electricity_kwh * factors.electricity,
    diesel: row.diesel_litres * factors.diesel,
    transport: row.bus_trips * factors.transport,
  };
}

function monthlyTotals(rows) {
  const totals = new Map();
  for (const row of rows) {
    const month = row.date.slice(0, 7);
    totals.set(month, (totals.get(month) || 0) + row.co2_kg);
  }
  return [...totals.entries()].sort(([a], [b]) => a.localeCompare(b)).slice(-12);
}

function svgNode(name, attributes) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, value] of Object.entries(attributes)) {
    node.setAttribute(key, value);
  }
  return node;
}

function renderTrend(rows) {
  const monthly = monthlyTotals(rows);
  const values = monthly.map(([, value]) => value);
  const maximum = Math.max(...values, 1) * 1.12;
  const left = 54;
  const right = 886;
  const top = 14;
  const bottom = 244;
  const x = (index) => left + (monthly.length === 1 ? 0 : (right - left) * index / (monthly.length - 1));
  const y = (value) => bottom - (bottom - top) * value / maximum;
  const grid = document.getElementById("chart-grid");
  const labels = document.getElementById("chart-labels");
  const points = document.getElementById("chart-points");
  grid.replaceChildren();
  labels.replaceChildren();
  points.replaceChildren();

  for (let tick = 0; tick <= 4; tick += 1) {
    const value = maximum * tick / 4;
    const yPosition = y(value);
    grid.append(
      svgNode("line", { x1: left, y1: yPosition, x2: right, y2: yPosition }),
      Object.assign(svgNode("text", { x: left - 8, y: yPosition + 3, "text-anchor": "end" }), {
        textContent: value >= 1000 ? `${formatShort(value / 1000)}k` : formatNumber(value),
      }),
    );
  }

  const path = monthly.map(([month, value], index) => `${index === 0 ? "M" : "L"} ${x(index)} ${y(value)}`).join(" ");
  document.getElementById("chart-line").setAttribute("d", path);
  document.getElementById("chart-area").setAttribute("d", `${path} L ${x(monthly.length - 1)} ${bottom} L ${left} ${bottom} Z`);

  monthly.forEach(([month, value], index) => {
    points.append(svgNode("circle", {
      cx: x(index),
      cy: y(value),
      r: 4,
      "aria-label": `${month}: ${formatNumber(value)} kg CO2e`,
    }));
    const label = document.createElement("span");
    label.textContent = new Date(`${month}-01T00:00:00Z`).toLocaleDateString("en", { month: "short" });
    labels.append(label);
  });
}

function renderSources() {
  sourceTotals = { electricity: 0, diesel: 0, transport: 0 };
  for (const row of recentRows) {
    const breakdown = sourceBreakdown(row);
    sourceTotals.electricity += breakdown.electricity;
    sourceTotals.diesel += breakdown.diesel;
    sourceTotals.transport += breakdown.transport;
  }

  const total = Object.values(sourceTotals).reduce((sum, value) => sum + value, 0);
  const sources = [
    ["electricity", "source-electricity", "bar-electricity"],
    ["diesel", "source-diesel", "bar-diesel"],
    ["transport", "source-transport", "bar-transport"],
  ];
  for (const [key, labelId, barId] of sources) {
    document.getElementById(labelId).textContent = `${formatShort(sourceTotals[key] / 1000)} t`;
    document.getElementById(barId).style.width = `${total ? sourceTotals[key] / total * 100 : 0}%`;
  }
}

function renderSavings() {
  const controls = [
    ["electricity-reduction", "electricity-reduction-value", "electricity"],
    ["diesel-reduction", "diesel-reduction-value", "diesel"],
    ["transport-reduction", "transport-reduction-value", "transport"],
  ];
  let dailySavings = 0;
  for (const [inputId, outputId, source] of controls) {
    const input = document.getElementById(inputId);
    const percent = Number(input.value);
    document.getElementById(outputId).textContent = `${percent}%`;
    dailySavings += (sourceTotals[source] / recentRows.length) * percent / 100;
  }
  const annualSavings = dailySavings * 365;
  document.getElementById("savings-total").textContent = `${formatNumber(annualSavings)} kg`;
  document.getElementById("savings-trees").textContent = formatNumber(annualSavings / 21);
}

function renderOverview(rows) {
  recentRows = rows.slice(-365);
  const total = recentRows.reduce((sum, row) => sum + row.co2_kg, 0);
  document.getElementById("metric-annual").textContent = formatNumber(total);
  document.getElementById("metric-daily").textContent = formatShort(total / recentRows.length);
  document.getElementById("metric-days").textContent = formatNumber(rows.length);
  document.getElementById("date-range").textContent =
    `${rows[0].date} to ${rows[rows.length - 1].date} · last ${recentRows.length} data days shown`;
  renderTrend(rows);
  renderSources();
  renderSavings();
}

function setupTabs() {
  const tabs = [...document.querySelectorAll("[data-tab]")];
  const selectTab = (tab) => {
    const selected = tab.dataset.tab;
    for (const item of tabs) {
      const active = item === tab;
      item.classList.toggle("active", active);
      item.setAttribute("aria-selected", String(active));
      item.tabIndex = active ? 0 : -1;
    }
    for (const panel of document.querySelectorAll("[data-panel]")) {
      panel.hidden = panel.dataset.panel !== selected;
    }
  };

  for (const tab of tabs) {
    tab.tabIndex = tab.classList.contains("active") ? 0 : -1;
    tab.addEventListener("click", () => selectTab(tab));
    tab.addEventListener("keydown", (event) => {
      const currentIndex = tabs.indexOf(tab);
      let nextIndex;
      if (event.key === "ArrowRight") {
        nextIndex = (currentIndex + 1) % tabs.length;
      } else if (event.key === "ArrowLeft") {
        nextIndex = (currentIndex - 1 + tabs.length) % tabs.length;
      } else if (event.key === "Home") {
        nextIndex = 0;
      } else if (event.key === "End") {
        nextIndex = tabs.length - 1;
      } else {
        return;
      }
      event.preventDefault();
      tabs[nextIndex].focus();
      selectTab(tabs[nextIndex]);
    });
  }
}

function setupCalculator() {
  document.getElementById("estimate-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const electricity = Number(document.getElementById("electricity-input").value);
    const diesel = Number(document.getElementById("diesel-input").value);
    const buses = Number(document.getElementById("bus-input").value);
    const breakdown = {
      electricity: electricity * factors.electricity,
      diesel: diesel * factors.diesel,
      transport: buses * factors.transport,
    };
    const total = Object.values(breakdown).reduce((sum, value) => sum + value, 0);
    document.getElementById("estimate-total").textContent = `${formatNumber(total)} kg CO₂e`;
    document.getElementById("estimate-breakdown").textContent =
      `Electricity ${formatNumber(breakdown.electricity)} · Diesel ${formatNumber(breakdown.diesel)} · Transport ${formatNumber(breakdown.transport)} kg`;
  });

  for (const input of document.querySelectorAll('input[type="range"]')) {
    input.addEventListener("input", renderSavings);
  }
}

async function loadData() {
  const status = document.getElementById("data-status");
  try {
    const response = await fetch("/data.json");
    if (!response.ok) {
      throw new Error(`Data request failed (${response.status})`);
    }
    const rows = await response.json();
    if (!Array.isArray(rows) || rows.length === 0) {
      throw new Error("The dashboard data file is empty");
    }
    campusRows = rows;
    renderOverview(campusRows);
    status.classList.add("ready");
    status.lastElementChild.textContent = `${formatNumber(rows.length)} simulated days loaded`;
    document.querySelector(".metric-grid").classList.remove("loading");
  } catch (error) {
    status.classList.add("error");
    status.lastElementChild.textContent = "Could not load dashboard data";
    const message = document.createElement("p");
    message.className = "load-error";
    message.textContent = `Dashboard data failed to load: ${error.message}`;
    document.querySelector(".metric-grid").replaceChildren(message);
  }
}

setupTabs();
setupCalculator();
loadData();
