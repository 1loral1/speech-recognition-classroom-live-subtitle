const API = "http://127.0.0.1:8000";

export const startRecord = async () => {
    await fetch(`${API}/start`, { method: "POST" });
}

export const stopRecord = async () => {
    await fetch(`${API}/stop`, { method: "POST" });
}

export const discardRecord = async () => {
    await fetch(`${API}/discard`, { method: "POST" });
}