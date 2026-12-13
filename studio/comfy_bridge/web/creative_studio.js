import { app } from "../../scripts/app.js";

app.registerExtension({
  name: "CreativeStudio.Launcher",
  async setup() {
    if (document.getElementById("creative-studio-launcher")) return;
    const link = document.createElement("a");
    link.id = "creative-studio-launcher";
    link.textContent = "Creative Studio";
    link.title = "Open your character, location and production library";
    link.href = "http://127.0.0.1:8767/";
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    Object.assign(link.style, {
      position: "fixed", bottom: "16px", right: "24px", zIndex: "1000",
      padding: "10px 16px", borderRadius: "8px", background: "#25646e",
      color: "white", textDecoration: "none", font: "14px system-ui",
      border: "1px solid #3d939c",
    });
    document.body.append(link);
  },
});
