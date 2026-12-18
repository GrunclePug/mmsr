//! The host API carries the launch token in plain HTTP, so a proxy taken from
//! the environment or the system must never see it. This file holds one test
//! because it sets process-wide proxy variables.

use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::time::Duration;

use spatial_api::SpatialApiClient;

#[test]
fn host_requests_bypass_configured_proxies() {
    let host = TcpListener::bind("127.0.0.1:0").unwrap();
    let proxy = TcpListener::bind("127.0.0.1:0").unwrap();
    proxy.set_nonblocking(true).unwrap();
    let proxy_url = format!("http://{}", proxy.local_addr().unwrap());
    for key in ["HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"] {
        std::env::set_var(key, &proxy_url);
    }
    // reqwest ignores HTTP_PROXY when REQUEST_METHOD is set (its CGI guard).
    for key in ["NO_PROXY", "no_proxy", "REQUEST_METHOD"] {
        std::env::remove_var(key);
    }

    let client = SpatialApiClient::new(format!("http://{}", host.local_addr().unwrap()))
        .with_token("launch-token");
    let server = std::thread::spawn(move || {
        let (mut socket, _) = host.accept().unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        let mut reader = BufReader::new(socket.try_clone().unwrap());
        let mut head = String::new();
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            if line == "\r\n" || line.is_empty() {
                break;
            }
            head.push_str(&line.to_ascii_lowercase());
        }
        socket
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
            )
            .unwrap();
        head
    });

    // A request sent to the proxy instead waits for the client's read
    // timeout, since nothing answers there, and the host thread never
    // returns: check the proxy before joining it.
    let answer = client.fetch_resources();
    let proxied = proxy.accept().is_ok();
    assert!(!proxied, "the request went to the proxy");
    assert_eq!(answer.unwrap(), serde_json::json!({}));
    let head = server.join().unwrap();
    assert!(head.starts_with("get /resources "), "{head}");
    assert!(head.contains("x-spatial-token: launch-token"), "{head}");
}
