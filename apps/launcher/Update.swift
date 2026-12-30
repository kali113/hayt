import AppKit
import CryptoKit
import Combine

struct Mirror: Equatable {
    let url: String
    let tagPrefix: String

    init(url: String, tagPrefix: String = "refs/tags/") {
        self.url = url
        self.tagPrefix = tagPrefix
    }

    init?(line: String) {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        guard !trimmed.isEmpty, !trimmed.hasPrefix("#") else { return nil }
        let parts = trimmed.split(maxSplits: 2, omittingEmptySubsequences: true, whereSeparator: \.isWhitespace)
        guard let rawURL = parts.first, rawURL.hasPrefix("https://") else { return nil }
        let prefix = parts.count > 1 ? String(parts[1]) : "refs/tags/"
        guard prefix.hasPrefix("refs/"), prefix.hasSuffix("/"), !prefix.contains("..") else { return nil }
        url = String(rawURL)
        tagPrefix = prefix
    }
}

struct Release: Decodable {
    struct Asset: Decodable {
        let name: String
        let digest: String?
    }
    let tag_name: String
    let assets: [Asset]
    let draft: Bool
    let prerelease: Bool
    /// The Git mirror that offered this release when GitHub did not answer. Such a release has no ZIP or checksum:
    /// mirror-update.sh installs it from its SSH-signed tag.
    var mirror: String? = nil
    var mirrorTagPrefix: String? = nil

    var archive: String { "Hayt-\(tag_name)-macOS-arm64.zip" }
    var digest: String? { assets.first { $0.name == archive }?.digest }

    /// A published `vMAJOR.MINOR.PATCH` release, not a draft or prerelease.
    private var stable: Bool {
        !draft && !prerelease && tag_name.range(of: #"^v[0-9]+[.][0-9]+[.][0-9]+\z"#, options: .regularExpression) != nil
    }

    func newer(than current: String) -> Bool {
        stable && current.compare(String(tag_name.dropFirst()), options: .numeric) == .orderedAscending
    }

    /// The releases older than `current` that can be installed again: each has its ZIP and checksum. Newest first.
    static func earlier(_ releases: [Release], than current: String, count: Int = 5) -> [Release] {
        let older = releases.filter {
            $0.stable && $0.digest != nil && String($0.tag_name.dropFirst()).compare(current, options: .numeric) == .orderedAscending
        }.sorted { $0.tag_name.compare($1.tag_name, options: .numeric) == .orderedDescending }
        return Array(older.prefix(count))
    }

    func install(in directory: URL, resources: URL) async throws {
        if let mirror {
            let signers = resources.appendingPathComponent("release-signers.txt")
            return try Self.run(resources.appendingPathComponent("mirror-update.sh"),
                                [directory.path, mirror, tag_name, signers.path, mirrorTagPrefix ?? "refs/tags/"])
        }
        guard let digest, digest.hasPrefix("sha256:") else {
            throw UpdateError("GitHub has no SHA-256 checksum for this release.")
        }
        let url = URL(string: "https://github.com/dartersfloss/hayt/releases/download/\(tag_name)/\(archive)")!
        let (file, response) = try await URLSession.shared.download(from: url)
        defer { try? FileManager.default.removeItem(at: file) }
        try Self.validate(response)
        let bytes = try Data(contentsOf: file, options: .mappedIfSafe)
        let hash = SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
        guard digest == "sha256:" + hash else { throw UpdateError("The downloaded checksum did not match.") }
        try Self.run(resources.appendingPathComponent("update.sh"), [directory.path, file.path, tag_name])
    }

    private static func run(_ script: URL, _ arguments: [String]) throws {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/bin/bash")
        process.arguments = [script.path] + arguments
        process.standardInput = FileHandle.nullDevice
        let pipe = Pipe()
        process.standardError = pipe
        process.standardOutput = pipe
        try process.run()
        let output = pipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        guard process.terminationStatus == 0 else {
            throw UpdateError(String(decoding: output.suffix(500), as: UTF8.self))
        }
    }

    static func validate(_ response: URLResponse) throws {
        guard let http = response as? HTTPURLResponse, http.statusCode == 200,
              response.url?.scheme == "https" else { throw UpdateError("Couldn’t reach the GitHub release. Try again later.") }
    }

    /// The newest release tag in `git ls-remote` output from a mirror under the pinned tag prefix.
    static func newest(lsRemote output: String, mirror: String, tagPrefix: String = "refs/tags/") -> Release? {
        output.split(separator: "\n").compactMap { line -> Release? in
            guard let ref = line.split(separator: "\t").last, ref.hasPrefix(tagPrefix) else { return nil }
            let release = Release(tag_name: String(ref.dropFirst(tagPrefix.count)), assets: [], draft: false,
                                  prerelease: false, mirror: mirror, mirrorTagPrefix: tagPrefix)
            return release.newer(than: "0") ? release : nil
        }.max { $0.tag_name.compare($1.tag_name, options: .numeric) == .orderedAscending }
    }

    /// Lists a mirror's release tags with Git, given 20 s. Nil when the mirror did not answer.
    static func tags(at mirror: Mirror) async -> String? {
        await withCheckedContinuation { done in
            DispatchQueue.global().async {
                let process = Process()
                process.executableURL = URL(fileURLWithPath: "/usr/bin/git")
                // Omit `--tags` so pinned Radicle `refs/namespaces/<DID>/refs/tags/*` prefixes are matched too.
                process.arguments = ["-c", "http.lowSpeedLimit=1000", "-c", "http.lowSpeedTime=15",
                                     "ls-remote", "--refs", mirror.url, "\(mirror.tagPrefix)v*"]
                var environment = ProcessInfo.processInfo.environment
                environment["GIT_TERMINAL_PROMPT"] = "0"
                process.environment = environment
                let pipe = Pipe()
                process.standardOutput = pipe
                process.standardError = FileHandle.nullDevice
                process.standardInput = FileHandle.nullDevice
                guard (try? process.run()) != nil else { return done.resume(returning: nil) }
                let stop = DispatchWorkItem { process.terminate() }
                DispatchQueue.global().asyncAfter(deadline: .now() + 20, execute: stop)
                let data = pipe.fileHandleForReading.readDataToEndOfFile()
                process.waitUntilExit()
                stop.cancel()
                done.resume(returning: process.terminationStatus == 0 ? String(decoding: data, as: UTF8.self) : nil)
            }
        }
    }

    static func tags(at mirror: String) async -> String? {
        await tags(at: Mirror(url: mirror))
    }
}

struct UpdateError: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

@MainActor
final class Updater: ObservableObject {
    @Published var available: Release?
    @Published var dismissedTag: String?
    @Published var checking = false
    @Published var installing = false
    @Published var notice: String?
    /// The releases to choose from, while the launcher asks which one to go back to.
    @Published var earlier: [Release]?
    /// The earlier release being installed.
    @Published var goingBack: Release?

    private var lastETag: String?
    private var lastCheckedAt: Date?
    private var pollTimer: Timer?

    nonisolated static let autoCheckInterval: TimeInterval = 30 * 60
    nonisolated static let focusCheckCooldown: TimeInterval = 15 * 60

    var showsBanner: Bool {
        if goingBack != nil { return true }
        guard let rel = available else { return false }
        return installing || dismissedTag != rel.tag_name
    }

    /// The release the banner is about.
    var bannerRelease: Release? {
        showsBanner ? goingBack ?? available : nil
    }

    nonisolated static func shouldAutoCheck(now: Date, lastChecked: Date?, cooldown: TimeInterval) -> Bool {
        guard let lastChecked else { return true }
        return now.timeIntervalSince(lastChecked) >= cooldown
    }

    /// HTTPS Git mirrors (one per line in mirrors.txt), asked when GitHub does not answer.
    static var mirrors: [Mirror] {
        guard let url = Bundle.main.url(forResource: "mirrors", withExtension: "txt"),
              let text = try? String(contentsOf: url, encoding: .utf8) else { return [] }
        return text.split(separator: "\n").compactMap { Mirror(line: String($0)) }
    }

    func dismissBanner() {
        dismissedTag = available?.tag_name
    }

    func showBanner() {
        dismissedTag = nil
    }

    func startAutoChecking(isPaused: @escaping () -> Bool) {
        checkIfStale(cooldown: Self.focusCheckCooldown, isPaused: isPaused)
        pollTimer?.invalidate()
        pollTimer = Timer.scheduledTimer(withTimeInterval: Self.autoCheckInterval, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.checkIfStale(cooldown: Self.autoCheckInterval, isPaused: isPaused)
            }
        }
    }

    func checkIfStale(cooldown: TimeInterval = Updater.focusCheckCooldown, isPaused: () -> Bool = { false }) {
        guard !checking, !installing, !isPaused() else { return }
        guard Self.shouldAutoCheck(now: Date(), lastChecked: lastCheckedAt, cooldown: cooldown) else { return }
        check(manual: false)
    }

    func check(manual: Bool = false) {
        guard !checking, !installing else { return }
        lastCheckedAt = Date()
        checking = true
        Task {
            defer { checking = false }
            guard let version = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String else {
                if manual { notice = "Can’t read the installed version." }
                return
            }
            do {
                let url = URL(string: "https://api.github.com/repos/dartersfloss/hayt/releases/latest")!
                var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 15)
                request.setValue("application/vnd.github+json", forHTTPHeaderField: "Accept")
                if !manual, let etag = lastETag {
                    request.setValue(etag, forHTTPHeaderField: "If-None-Match")
                }
                let (data, response) = try await URLSession.shared.data(for: request)
                if let http = response as? HTTPURLResponse, http.statusCode == 304 {
                    return
                }
                try Release.validate(response)
                if let http = response as? HTTPURLResponse,
                   let etag = http.value(forHTTPHeaderField: "ETag"), !etag.isEmpty {
                    lastETag = etag
                }
                let release = try JSONDecoder().decode(Release.self, from: data)
                available = release.newer(than: version) ? release : nil
                if manual {
                    if available != nil {
                        dismissedTag = nil
                    } else {
                        notice = "Hayt v\(version) is up to date."
                    }
                }
            } catch {
                // GitHub did not answer: ask the mirrors, in order, for a newer signed release tag.
                for mirror in Self.mirrors {
                    guard let output = await Release.tags(at: mirror) else { continue }
                    let release = Release.newest(lsRemote: output, mirror: mirror.url, tagPrefix: mirror.tagPrefix)
                    available = release.flatMap { $0.newer(than: version) ? $0 : nil }
                    if manual {
                        if available != nil {
                            dismissedTag = nil
                        } else {
                            notice = "Hayt v\(version) is up to date. GitHub didn’t answer, so a mirror was checked."
                        }
                    }
                    return
                }
                if manual { notice = error.localizedDescription }
            }
        }
    }

    /// Asks GitHub for the last five releases older than this one; the launcher then offers them.
    func loadEarlier() {
        guard !checking, !installing else { return }
        // A Git checkout keeps its sources: update.sh would only rebuild the launcher from them.
        guard !FileManager.default.fileExists(atPath: root.appendingPathComponent(".git").path) else {
            notice = "This Hayt folder is a Git checkout. To go back, check out the earlier release tag and run ./setup.sh."
            return
        }
        checking = true
        Task {
            defer { checking = false }
            guard let version = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String else {
                notice = "Can’t read the installed version."
                return
            }
            do {
                let url = URL(string: "https://api.github.com/repos/dartersfloss/hayt/releases?per_page=30")!
                var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 15)
                request.setValue("application/vnd.github+json", forHTTPHeaderField: "Accept")
                let (data, response) = try await URLSession.shared.data(for: request)
                try Release.validate(response)
                let found = Release.earlier(try JSONDecoder().decode([Release].self, from: data), than: version)
                if found.isEmpty {
                    notice = "There is no release earlier than v\(version) to go back to."
                } else {
                    earlier = found
                }
            } catch {
                notice = error.localizedDescription
            }
        }
    }

    func goBack(to release: Release) {
        guard !installing, !checking else { return }
        earlier = nil
        goingBack = release
        install(release)
    }

    func install() {
        guard let release = available else { return }
        install(release)
    }

    private func install(_ release: Release) {
        guard !installing, !checking, let resources = Bundle.main.resourceURL else {
            goingBack = nil
            return
        }
        installing = true
        Task {
            do {
                try await release.install(in: root, resources: resources)
                available = nil
                dismissedTag = nil
                let configuration = NSWorkspace.OpenConfiguration()
                configuration.createsNewApplicationInstance = true
                do {
                    _ = try await NSWorkspace.shared.openApplication(at: Bundle.main.bundleURL, configuration: configuration)
                    NSApp.terminate(nil)
                } catch {
                    notice = "\(release.tag_name) is installed. Quit and reopen Hayt.app to finish."
                }
            } catch {
                notice = "Installing \(release.tag_name) failed. \(error.localizedDescription)"
            }
            installing = false
            goingBack = nil
        }
    }
}
