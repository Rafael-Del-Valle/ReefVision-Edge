// Included only by the qualification driver in a temporary copy of the launcher crate.
#[cfg(test)]
mod launcher_identity_witness {
    use super::*;
    use std::collections::BTreeSet;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;

    #[derive(Clone, Copy)]
    enum Reply {
        SameUser,
        EarlierVersion,
        Foreign,
    }

    fn fixture(mode: Reply, requests: usize) -> (Station, thread::JoinHandle<Vec<String>>) {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let directory = PathBuf::from(std::env::var_os("EDGE_IDENTITY_WITNESS").unwrap())
            .join(port.to_string());
        fs::create_dir_all(&directory).unwrap();
        fs::write(directory.join("desktop.port"), port.to_string()).unwrap();
        let secret = secret(&directory).unwrap();
        let fixture_secret = secret.clone();
        let server = thread::spawn(move || {
            let mut nonces = Vec::new();
            for _ in 0..requests {
                let (mut stream, _) = listener.accept().unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(4)))
                    .unwrap();
                let mut reader = BufReader::new(&stream);
                let mut header = String::new();
                loop {
                    let mut line = String::new();
                    let n = reader.read_line(&mut line).unwrap();
                    assert!(n > 0 && header.len() < 4096);
                    if line == "\r\n" {
                        break;
                    }
                    header.push_str(&line);
                }
                let request_path = header.split_whitespace().nth(1).unwrap();
                let nonce = request_path
                    .strip_prefix("/api/recovery/identity/")
                    .unwrap();
                assert!(nonce.len() == 32 && nonce.bytes().all(|b| b.is_ascii_hexdigit()));
                assert!(!header.contains(&fixture_secret));
                assert!(!header.to_lowercase().contains("x-edge-desktop:"));
                assert!(!header.to_lowercase().contains("cookie:"));
                nonces.push(nonce.to_owned());
                let key = if matches!(mode, Reply::Foreign) {
                    "unrelated-test-service"
                } else {
                    &fixture_secret
                };
                let proof: String = Sha256::digest(format!("{nonce}:{key}"))
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect();
                let version = if matches!(mode, Reply::EarlierVersion) {
                    "0.2.0"
                } else {
                    env!("CARGO_PKG_VERSION")
                };
                let body = serde_json::json!({"proof":proof,"version":version}).to_string();
                write!(stream,"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",body.len(),body).unwrap();
            }
            nonces
        });
        let station = Station {
            executable: directory.join("intentionally-absent.exe"),
            directory,
            port: AtomicU16::new(port),
            secret,
            process_fault: AtomicBool::new(false),
            closing: AtomicBool::new(false),
            window_label: Mutex::new(String::new()),
            log_lock: Mutex::new(()),
        };
        (station, server)
    }

    #[test]
    fn foreign_listener_cannot_identify_as_current_station() {
        let (station, server) = fixture(Reply::Foreign, 1);
        assert!(!station.identity());
        assert_eq!(server.join().unwrap().len(), 1);
    }

    #[test]
    fn owned_current_service_reattaches_twice_with_fresh_challenges() {
        let (station, server) = fixture(Reply::SameUser, 2);
        station.launch().unwrap();
        station.launch().unwrap();
        let unique: BTreeSet<_> = server.join().unwrap().into_iter().collect();
        assert_eq!(unique.len(), 2);
    }

    #[test]
    fn owned_older_service_is_left_running() {
        let (station, server) = fixture(Reply::EarlierVersion, 1);
        assert!(station
            .launch()
            .unwrap_err()
            .contains("earlier Edge service is running"));
        assert_eq!(server.join().unwrap().len(), 1);
    }
}
