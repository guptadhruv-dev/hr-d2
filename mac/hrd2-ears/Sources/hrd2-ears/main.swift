import FluidAudio
import Foundation
import Network

enum EarsError: Error {
    case notReady
}

func log(_ message: String) {
    let stamp = ISO8601DateFormatter().string(from: Date())
    FileHandle.standardOutput.write(Data("\(stamp) \(message)\n".utf8))
}

actor Engine {
    static let sampleRate = 16_000
    private static let trailingSilence = [Float](repeating: 0, count: sampleRate / 2)
    private static let variant = "offline"

    private let base: URL
    private let directory: URL
    private var manager: UnifiedAsrManager?

    init(base: URL) {
        self.base = base
        directory = base.appendingPathComponent(Repo.parakeetUnified.folderName, isDirectory: true)
    }

    var isReady: Bool { manager != nil }

    func prepare() async throws {
        guard manager == nil else { return }
        let missing = ModelNames.ParakeetUnified.requiredModels(variant: Self.variant).contains {
            !FileManager.default.fileExists(atPath: directory.appendingPathComponent($0).path)
        }
        if missing {
            log("downloading Parakeet Unified to \(base.path)")
            try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
            try await ModelHub.download(.parakeetUnified, to: base, variant: Self.variant)
        }
        let loaded = UnifiedAsrManager()
        try await loaded.loadModels(from: directory)
        _ = try? await loaded.transcribe([Float](repeating: 0, count: Self.sampleRate) + Self.trailingSilence)
        manager = loaded
        log("Parakeet Unified ready")
    }

    func transcribe(_ samples: [Float]) async throws -> String {
        guard let manager else { throw EarsError.notReady }
        let text = try await manager.transcribe(samples + Self.trailingSilence)
        return text.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

struct Request {
    let method: String
    let path: String
    let headers: [String: String]
    let body: Data
}

struct Response {
    let status: Int
    let body: Data

    static func json(_ status: Int, _ object: [String: Any]) -> Response {
        let data = (try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])) ?? Data()
        return Response(status: status, body: data)
    }

    var serialized: Data {
        let reason = [200: "OK", 400: "Bad Request", 404: "Not Found", 413: "Payload Too Large",
                      500: "Internal Server Error", 503: "Service Unavailable"][status] ?? "Error"
        var head = "HTTP/1.1 \(status) \(reason)\r\n"
        head += "Content-Type: application/json\r\nContent-Length: \(body.count)\r\nConnection: close\r\n\r\n"
        return Data(head.utf8) + body
    }
}

final class Connection: @unchecked Sendable {
    private static let maxBody = 64 * 1_024 * 1_024
    private static let separator = Data("\r\n\r\n".utf8)

    private let connection: NWConnection
    private let engine: Engine
    private var buffer = Data()

    init(_ connection: NWConnection, engine: Engine) {
        self.connection = connection
        self.engine = engine
    }

    func start() {
        connection.start(queue: .global(qos: .userInitiated))
        receive()
    }

    private func receive() {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 1 << 20) { [self] data, _, done, error in
            if let data { buffer.append(data) }
            switch parse() {
            case .complete(let request):
                Task { await self.reply(to: request) }
            case .rejected(let response):
                send(response)
            case .incomplete where done || error != nil:
                connection.cancel()
            case .incomplete:
                receive()
            }
        }
    }

    private enum Parse {
        case incomplete
        case complete(Request)
        case rejected(Response)
    }

    private func parse() -> Parse {
        guard let end = buffer.range(of: Self.separator) else { return .incomplete }
        guard let head = String(data: buffer[..<end.lowerBound], encoding: .utf8) else {
            return .rejected(.json(400, ["error": "bad header"]))
        }
        let lines = head.components(separatedBy: "\r\n")
        let parts = lines.first?.split(separator: " ") ?? []
        guard parts.count >= 2 else { return .rejected(.json(400, ["error": "bad request line"])) }
        var headers: [String: String] = [:]
        for line in lines.dropFirst() {
            guard let colon = line.firstIndex(of: ":") else { continue }
            let key = line[..<colon].trimmingCharacters(in: .whitespaces).lowercased()
            headers[key] = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
        }
        let length = Int(headers["content-length"] ?? "0") ?? 0
        guard length <= Self.maxBody else { return .rejected(.json(413, ["error": "audio too long"])) }
        let bodyStart = end.upperBound
        guard buffer.count - bodyStart >= length else { return .incomplete }
        let body = buffer.subdata(in: bodyStart..<(bodyStart + length))
        let path = String(parts[1]).components(separatedBy: "?")[0]
        return .complete(Request(method: String(parts[0]), path: path, headers: headers, body: body))
    }

    private func reply(to request: Request) async {
        send(await route(request))
    }

    private func route(_ request: Request) async -> Response {
        switch (request.method, request.path) {
        case ("GET", "/health"):
            let ready = await engine.isReady
            return .json(ready ? 200 : 503, [
                "status": ready ? "ok" : "loading",
                "model": "parakeet-unified-en-0.6b",
                "sample_rate": Engine.sampleRate,
            ])
        case ("POST", "/v1/transcribe"):
            return await transcribe(request.body)
        default:
            return .json(404, ["error": "not found"])
        }
    }

    private func transcribe(_ body: Data) async -> Response {
        guard body.count >= 2, body.count % 2 == 0 else {
            return .json(400, ["error": "body must be 16 kHz mono PCM16 little-endian"])
        }
        let samples = body.withUnsafeBytes { raw in
            raw.bindMemory(to: Int16.self).map { Float(Int16(littleEndian: $0)) / 32_768 }
        }
        let audioSeconds = Double(samples.count) / Double(Engine.sampleRate)
        let start = ContinuousClock.now
        do {
            let text = try await engine.transcribe(samples)
            let elapsed = start.duration(to: .now)
            let seconds = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18
            log(String(format: "transcribed %.1fs of audio in %.3fs", audioSeconds, seconds))
            return .json(200, ["text": text, "audio_seconds": audioSeconds, "seconds": seconds])
        } catch EarsError.notReady {
            return .json(503, ["error": "model loading"])
        } catch {
            log("transcription failed: \(error)")
            return .json(500, ["error": "\(error)"])
        }
    }

    private func send(_ response: Response) {
        connection.send(content: response.serialized, completion: .contentProcessed { [connection] _ in
            connection.cancel()
        })
    }
}

func option(_ name: String) -> String? {
    let args = CommandLine.arguments
    guard let index = args.firstIndex(of: name), index + 1 < args.count else { return nil }
    return args[index + 1]
}

let port = UInt16(option("--port") ?? "8090") ?? 8090
let modelsBase = option("--models").map { URL(fileURLWithPath: $0, isDirectory: true) }
    ?? FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("FluidAudio", isDirectory: true)
        .appendingPathComponent("Models", isDirectory: true)

let engine = Engine(base: modelsBase)
let parameters = NWParameters.tcp
parameters.allowLocalEndpointReuse = true
let listener = try NWListener(using: parameters, on: NWEndpoint.Port(rawValue: port)!)
listener.newConnectionHandler = { Connection($0, engine: engine).start() }
listener.stateUpdateHandler = { state in
    if case .ready = state { log("listening on port \(port)") }
    if case .failed(let error) = state {
        log("listener failed: \(error)")
        exit(1)
    }
}
listener.start(queue: .global(qos: .userInitiated))

Task {
    do {
        try await engine.prepare()
    } catch {
        log("model load failed: \(error)")
        exit(1)
    }
}

dispatchMain()
