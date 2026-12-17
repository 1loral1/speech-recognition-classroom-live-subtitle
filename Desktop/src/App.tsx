import { useEffect, useState } from "react";
import { discardRecord, startRecord, stopRecord } from "./api";
import "./App.css";

function App() {
  const [text, setText] = useState<string>("");

  useEffect(() => {
    let ws: WebSocket | null = null;
    let reconnectTimer: number | null = null;
    let unmounted = false;

    const connect = () => {
      if (unmounted) return;
      ws = new WebSocket("ws://127.0.0.1:8000/ws/transcribe");

      ws.onopen = () => {
        console.log("[WS] Connected");
      };

      ws.onmessage = (event) => {
        setText(String(event.data));
        console.log("[WS] Message:", event.data);
      };

      ws.onerror = (err) => {
        console.error("[WS] Error:", err);
      };

      ws.onclose = (event) => {
        console.log("[WS] Closed:", event.code, event.reason);
        if (!unmounted) {
          reconnectTimer = window.setTimeout(connect, 2000);
        }
      };
    };

    connect();

    return () => {
      unmounted = true;
      if (reconnectTimer !== null) {
        clearTimeout(reconnectTimer);
      }
      ws?.close();
    };
  }, []);

  return (
    <main className="container">
      <button onClick={startRecord}>Start</button>
      <button onClick={stopRecord}>Stop</button>
      <button
        onClick={async () => {
          await discardRecord();
          setText("");
        }}
        >
        Clear audio and text
      </button>
      <div>{text}</div>
    </main>
  );
}

export default App;

// const [greetMsg, setGreetMsg] = useState("");
// const [name, setName] = useState("");

// async function greet() {
//   // Learn more about Tauri commands at https://tauri.app/develop/calling-rust/
//   setGreetMsg(await invoke("greet", { name }));
// }
