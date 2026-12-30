import Foundation

let root = URL(fileURLWithPath: "/")

@main
struct UpdateTests {
    @MainActor
    static func main() throws {
        func release(_ tag: String, draft: Bool = false, prerelease: Bool = false) -> Release {
            Release(tag_name: tag, assets: [], draft: draft, prerelease: prerelease)
        }
        precondition(release("v0.1.10").newer(than: "0.1.9"))
        precondition(release("v1.0.0").newer(than: "0.99.99"))
        for tag in ["v0.1.2", "v0.1.1", "v0.1.3-beta", "v2x3x4", "v1.2.3/other"] {
            precondition(!release(tag).newer(than: "0.1.2"))
        }
        precondition(!release("v1.0.0", draft: true).newer(than: "0.1.2"))
        precondition(!release("v1.0.0", prerelease: true).newer(than: "0.1.2"))
        let json = """
        {"tag_name":"v1.2.3","draft":false,"prerelease":false,"assets":[
            {"name":"other","digest":"wrong"},
            {"name":"Hayt-v1.2.3-macOS-arm64.zip","digest":"sha256:example"}]}
        """
        let update = try JSONDecoder().decode(Release.self, from: Data(json.utf8))
        precondition(update.digest == "sha256:example")
        let tags = "a\trefs/tags/v0.1.9\nb\trefs/tags/v0.1.10\nc\trefs/tags/v0.2.0-beta\nd\trefs/tags/v9x\n"
        let mirrored = Release.newest(lsRemote: tags, mirror: "https://mirror.invalid/Hayt.git")
        precondition(mirrored?.tag_name == "v0.1.10" && mirrored?.mirror == "https://mirror.invalid/Hayt.git")
        precondition(Release.newest(lsRemote: "", mirror: "x") == nil)
        precondition(update.mirror == nil)
        precondition(Mirror(line: "https://mirror.invalid/Hayt.git") == Mirror(url: "https://mirror.invalid/Hayt.git", tagPrefix: "refs/tags/"))
        let nsPrefix = "refs/namespaces/z6MkDelegate/refs/tags/"
        precondition(Mirror(line: "https://mirror.invalid/Hayt.git \(nsPrefix)") == Mirror(url: "https://mirror.invalid/Hayt.git", tagPrefix: nsPrefix))
        precondition(Mirror(line: "# comment") == nil)
        precondition(Mirror(line: "http://mirror.invalid/Hayt.git") == nil)
        precondition(Mirror(line: "https://mirror.invalid/Hayt.git ../bad/") == nil)
        precondition(Mirror(line: "https://mirror.invalid/Hayt.git heads/tags/") == nil)
        let nsTags = "a\t\(nsPrefix)v0.1.2\nb\trefs/namespaces/z6MkUntrusted/refs/tags/v9.9.9\nc\t\(nsPrefix)v0.1.10\n"
        let nsMirrored = Release.newest(lsRemote: nsTags, mirror: "https://mirror.invalid/Hayt.git", tagPrefix: nsPrefix)
        precondition(nsMirrored?.tag_name == "v0.1.10" && nsMirrored?.mirrorTagPrefix == nsPrefix)

        let now = Date(timeIntervalSince1970: 10_000)
        precondition(Updater.shouldAutoCheck(now: now, lastChecked: nil, cooldown: 900))
        precondition(!Updater.shouldAutoCheck(now: now, lastChecked: now.addingTimeInterval(-899), cooldown: 900))
        precondition(Updater.shouldAutoCheck(now: now, lastChecked: now.addingTimeInterval(-900), cooldown: 900))

        let updater = Updater()
        precondition(!updater.showsBanner)
        updater.available = release("v0.1.1")
        precondition(updater.showsBanner)
        updater.dismissBanner()
        precondition(updater.available?.tag_name == "v0.1.1" && !updater.showsBanner)
        updater.showBanner()
        precondition(updater.showsBanner)
        updater.dismissBanner()
        updater.available = release("v0.1.2")
        precondition(updater.showsBanner, "newer release must re-show banner after dismissing an older tag")
    }
}
