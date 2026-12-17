// Learn more about Tauri commands at https://tauri.app/develop/calling-rust/
#[tauri::command]
async fn greet() -> () {
    _ = test_python_server().await.map_err(|e| format!("{}", e));
}

async fn test_python_server() -> Result<(), reqwest::Error> {
    let body = reqwest::get("http://127.0.0.1:8000/")
    .await?
    .text()
    .await?;

    println!("{}", body);
    Ok(())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .invoke_handler(tauri::generate_handler![greet])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}