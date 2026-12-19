import { app } from "../../scripts/app.js";

app.registerExtension({
  name: "CreativeStudio.Launcher",
  async setup() {
    const existing = document.getElementById("creative-studio-launcher");
    let port;
    try {
      const response = await fetch(new URL("./launcher.json", import.meta.url), { cache: "no-store" });
      if (!response.ok) throw new Error("Studio launcher configuration is unavailable");
      ({ port } = await response.json());
      if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error("Invalid Studio port");
    } catch (error) {
      console.error("[Creative Studio]", error);
      return;
    }
    const link = document.createElement("a");
    link.id = "creative-studio-launcher";
    link.textContent = "Creative Studio";
    link.title = "Open the standalone Creative Studio Director and production library";
    link.href = `http://127.0.0.1:${port}/`;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    Object.assign(link.style, {
      position: "fixed", bottom: "16px", right: "24px", zIndex: "1000",
      padding: "10px 16px", borderRadius: "8px", background: "#25646e",
      color: "white", textDecoration: "none", font: "14px system-ui",
      border: "1px solid #3d939c",
    });
    if (existing) existing.replaceWith(link);
    else document.body.append(link);
  },
});
