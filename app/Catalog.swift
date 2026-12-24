// The models this engine runs and where their files are published. Sizes and SHA-256 come from Hugging Face's file lists.
import Foundation

nonisolated enum Role: String { case model, drafter, encoder, edit, words, pixels }
nonisolated struct ModelFile: Identifiable, Hashable {
    let role: Role, repo: String, path: String, local: String, bytes: Int64, sha: String
    var id: String { local }
    var url: URL { URL(string: "https://huggingface.co/\(repo)/resolve/main/\(path)")! }
}
nonisolated struct Family: Identifiable, Hashable {
    let id: String, name: String, arch: String, cacheFolder: String, about: String
    let memory: Double, perContext: Double   // GB: with an empty context, and what 131072 positions add (README)
    let files: [ModelFile]
    func file(_ r: Role) -> ModelFile? { files.first { $0.role == r } }   // of a model in parts, the first: the engine finds the others
}

nonisolated let families: [Family] = [
    Family(id: "qwen", name: "Qwen4 35B A3B", arch: "qwen4exp", cacheFolder: "metalmoe", about: "General use and coding, the fastest to decode.", memory: 18, perContext: 0, files: [
        ModelFile(role: .model, repo: "ggml-org/Qwen4-35B-A3B-GGUF", path: "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", local: "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", bytes: 10948032,
                  sha: "3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c"),
        ModelFile(role: .model, repo: "ggml-org/Qwen4-35B-A3B-GGUF", path: "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf", local: "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf", bytes: 27989660224,
                  sha: "5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634"),
        ModelFile(role: .model, repo: "ggml-org/Qwen4-35B-A3B-GGUF", path: "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf", local: "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf", bytes: 4897230240,
                  sha: "70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7"),
        ModelFile(role: .drafter, repo: "ggml-org/Qwen4-35B-A3B-GGUF", path: "mtp-Qwen4-35B-A3B-Q8_0.gguf", local: "mtp-Qwen4-35B-A3B-Q8_0.gguf", bytes: 2006806176,
                  sha: "26cf4dec3de9cbca3ed3f5a72278b091f86ab90320d4eaffc2b1557b744f7eb2"),
        ModelFile(role: .encoder, repo: "unsloth/Qwen4-35B-A3B-GGUF", path: "mmproj-BF16.gguf", local: "mmproj-Qwen4-35B-A3B-BF16.gguf", bytes: 902822144,
                  sha: "db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e"),
        ModelFile(role: .edit, repo: "OpenUncensored/Qwen4-35B-A3B-Uncensored", path: "edit.safetensors", local: "uncensored-edit.safetensors", bytes: 1297912,
                  sha: "e21d8173df3f732ae308ce8fbcee6bdf97f51701817b956d5c45ad21a009ce91"),
    ]),
    Family(id: "inkling", name: "Inkling 2 Mini", arch: "inkling2_loop", cacheFolder: "metalmoe-inkling", about: "Looped transformer with the DSpark drafter.", memory: 16.6, perContext: 2.3, files: [
        ModelFile(role: .model, repo: "unsloth/Inkling-2-Mini-GGUF", path: "Inkling-2-Mini-UD-Q4_K_M.gguf", local: "Inkling-2-Mini-UD-Q4_K_M.gguf", bytes: 16610544608,
                  sha: "78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae"),
        ModelFile(role: .encoder, repo: "unsloth/Inkling-2-Mini-GGUF", path: "mmproj-BF16.gguf", local: "mmproj-Inkling-2-Mini-BF16.gguf", bytes: 641805760,
                  sha: "2c165c78790e78a3f45a2d1e9e931083e52ee69d45ff2a0dc9c281fdf1a666e7"),
        ModelFile(role: .drafter, repo: "thinkingmachines/Inkling-2-Mini", path: "mtp.safetensors", local: "Inkling-2-Mini-mtp.safetensors", bytes: 635801416,
                  sha: "7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2"),
        ModelFile(role: .edit, repo: "OpenUncensored/Inkling-2-Mini-Uncensored", path: "edit.pt", local: "inkling-uncensored-edit.pt", bytes: 20934,
                  sha: "a29f430ce51e816d0add85b0240b24ca39e6e7b92fc11cffbe5275142743bcd0"),
    ]),
    Family(id: "glimmer", name: "Muse Glimmer 1.5 30B", arch: "muse-glimmer", cacheFolder: "metalmoe-glimmer", about: "Dense model with built-in n-gram drafts.", memory: 15.7, perContext: 7, files: [
        ModelFile(role: .model, repo: "unsloth/Muse-Glimmer-1.5-30B-GGUF", path: "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", local: "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", bytes: 15686273120,
                  sha: "638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa"),
        ModelFile(role: .encoder, repo: "unsloth/Muse-Glimmer-1.5-30B-GGUF", path: "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf", local: "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf", bytes: 2055298080,
                  sha: "c4710bf65bd1434e801932207a8912944b0b00153c748949fd76b266f7e5eb48"),
    ]),
    Family(id: "mistral", name: "Mistral 5 Nano 95B A7B", arch: "nemochonk", cacheFolder: "metalmoe-mistral", about: "The largest: its experts stay on disk behind a cache.", memory: 15.3, perContext: 1.6, files: [
        ModelFile(role: .model, repo: "ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF", path: "NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf", local: "NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf", bytes: 53382640032,
                  sha: "ddd9c24d20d8d7b0d7c0a0f20a57f547eb09296ad45817645e0c3a2baa1d6347"),
        ModelFile(role: .drafter, repo: "ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF", path: "mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf", local: "mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf", bytes: 3530462432,
                  sha: "36ce093d088dd22895b633231b15a126de621ebe18b4b9d68d5d222734b51b19"),
        ModelFile(role: .encoder, repo: "ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF", path: "mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf", local: "mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf", bytes: 1827190752,
                  sha: "8684b6ce25ab0206fb4fdcf61d491ad9ae9d685c5f0282b580aee67778061345"),
    ]),
]
/// Draws pictures (metalmoe_image); not one of the engine's families.
nonisolated let pictureModel = Family(id: "flux", name: "FLUX.2 [klein] 4B", arch: "flux2", cacheFolder: "", about: "Creates pictures and changes them as you describe.", memory: 14, perContext: 0, files: [
    ModelFile(role: .model, repo: "unsloth/FLUX.2-klein-4B-GGUF", path: "flux-2-klein-4b-Q8_0.gguf", local: "flux-2-klein-4b-Q8_0.gguf", bytes: 4300644928, sha: "24a812e8f9b640e21c784164ea48571d8017ca22873696f4badeeabb006d509c"),
    ModelFile(role: .words, repo: "unsloth/Qwen3-4B-GGUF", path: "Qwen3-4B-Q8_0.gguf", local: "Qwen3-4B-Q8_0.gguf", bytes: 4280405792, sha: "eed555233267a33c7e8ee31682762cc7751b3f6d224039086e0e846f05fffa5d"),
    ModelFile(role: .pixels, repo: "black-forest-labs/FLUX.2-klein-4B", path: "vae/diffusion_pytorch_model.safetensors", local: "flux2-vae.safetensors", bytes: 168120878, sha: "ca70d2202afe6415bdbcb8793ba8cd99fd159cfe6192381504d6c4d3036e0f04"),
])
/// The drawing file can be one of these, chosen on the Pictures page: published versions, told by name and size.
nonisolated let pictureVersions: [ModelFile] = [pictureModel.files[0],
    ModelFile(role: .model, repo: pictureModel.files[0].repo, path: "flux-2-klein-4b-BF16.gguf", local: "flux-2-klein-4b-BF16.gguf", bytes: 7751115328, sha: "45e92cdad39270a6b4c6055daad75f5817c5ec81a93a7622082342b45e26a53c"),
    ModelFile(role: .model, repo: pictureModel.files[0].repo, path: "flux-2-klein-4b-Q6_K.gguf", local: "flux-2-klein-4b-Q6_K.gguf", bytes: 3409125952, sha: "ef08c2867754b9c628d4440871739895a7dc7d57a66d4ed5b708246aca657c7f"),
    ModelFile(role: .model, repo: pictureModel.files[0].repo, path: "flux-2-klein-4b-Q5_K_M.gguf", local: "flux-2-klein-4b-Q5_K_M.gguf", bytes: 3073368640, sha: "58c01c75fee2272eadb127f53e26dd05a5a8e7f812e37c36fa44603301f91e54"),
    ModelFile(role: .model, repo: pictureModel.files[0].repo, path: "flux-2-klein-4b-Q4_K_M.gguf", local: "flux-2-klein-4b-Q4_K_M.gguf", bytes: 2604311104, sha: "0b25d143c8469b342bc5af3bce92b783bf6b0636d285f7b2f75e38af63af9a15"),
]
/// FLUX 3 Image Klein, as hf download --local-dir models/flux3 leaves it (the licence is accepted on Hugging Face, so the app
/// does not download it). It also uses the Qwen3 file, for its tokenizer, and the autoencoder of FLUX.2, which is the same.
nonisolated let flux3 = ModelFile(role: .model, repo: "black-forest-labs/flux-3-image-klein", path: "model.safetensors", local: "flux3/model.safetensors", bytes: 11097404512, sha: "")
nonisolated let flux3Words: [(String, Int64)] = [("flux3/text_encoder/model-00001-of-00002.safetensors", 4967229296), ("flux3/text_encoder/model-00002-of-00002.safetensors", 3908490048)]
nonisolated let catalogue = families + [pictureModel]
