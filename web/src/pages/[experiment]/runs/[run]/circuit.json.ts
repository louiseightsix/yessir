import type { APIRoute } from "astro";
import { getSiteData, loadRunCircuit } from "../../../../lib/data";

export function getStaticPaths() {
  return getSiteData().experiments.flatMap((e) =>
    e.runs
      .filter((r) => r.hasCircuit)
      .map((r) => ({ params: { experiment: e.name, run: r.name } })),
  );
}

export const GET: APIRoute = ({ params }) => {
  const experiment = params.experiment ?? "";
  const runName = params.run ?? "";
  const circuit = loadRunCircuit(experiment, runName);
  if (!circuit) {
    return new Response(JSON.stringify({ error: "circuit.json not found" }), {
      status: 404,
      headers: { "Content-Type": "application/json" },
    });
  }
  return new Response(JSON.stringify(circuit), {
    headers: { "Content-Type": "application/json; charset=utf-8" },
  });
};
