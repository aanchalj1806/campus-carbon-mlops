const fs = require("node:fs");
const path = require("node:path");

const root = path.resolve(__dirname, "..");
const sourcePath = path.join(root, "data", "campus_data.csv");
const outputPath = path.join(root, "public", "data.json");
const csv = fs.readFileSync(sourcePath, "utf8").trim();
const [headerLine, ...lines] = csv.split(/\r?\n/);
const headers = headerLine.split(",");
const requiredColumns = [
  "date",
  "electricity_kwh",
  "diesel_litres",
  "bus_trips",
  "co2_kg",
];

for (const column of requiredColumns) {
  if (!headers.includes(column)) {
    throw new Error(`Missing required column in ${sourcePath}: ${column}`);
  }
}

const rows = lines.filter(Boolean).map((line, index) => {
  const values = line.split(",");
  if (values.length !== headers.length) {
    throw new Error(`Invalid CSV row ${index + 2}: expected ${headers.length} fields`);
  }

  const row = {};
  headers.forEach((header, fieldIndex) => {
    if (header === "date") {
      row.date = values[fieldIndex];
      return;
    }

    const value = Number(values[fieldIndex]);
    if (!Number.isFinite(value)) {
      throw new Error(`Invalid number in CSV row ${index + 2}, column ${header}`);
    }
    row[header] = value;
  });
  return row;
});

if (rows.length === 0) {
  throw new Error(`No data rows found in ${sourcePath}`);
}

fs.mkdirSync(path.dirname(outputPath), { recursive: true });
fs.writeFileSync(outputPath, `${JSON.stringify(rows)}\n`);
console.log(`Built ${rows.length} dashboard data rows at ${outputPath}`);
