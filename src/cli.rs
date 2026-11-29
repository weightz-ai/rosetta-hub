//! Unified `rosetta-hub` CLI:
//!
//! Everyday commands (auto-matches `.wmap` & `.wskl`, hides temp `.wact` plumbing):
//!   rosetta-hub run <skill> --model <model> --prompt <text> [--alpha X] [--compare] [--map FILE]
//!   rosetta-hub monitor <skill> --model <model> --prompt <text> [--map FILE]
//!   rosetta-hub map model <model> [--hub FILE] [--anchors FILE] [--out FILE] [--n-train 192]
//!   rosetta-hub map skill <name> --model <model> --prompts <file> --instruction <sys> [--baseline <sys>] [--desc DESC] [--out FILE]
//!   rosetta-hub list [--library DIR]
//!   rosetta-hub inspect <file.whub|wmap|wskl>
//!
//! Advanced / diagnostic commands:
//!   rosetta-hub build-hub       --acts a.wact,b.wact,... --anchors anchors_v1.txt --out hub.whub [--id ID] [--rank 48]
//!   rosetta-hub map model       --acts model.wact [--hub FILE] [--out FILE] [--n-train 192]
//!   rosetta-hub map skill       <name> --map teacher.wmap --off-acts neg.wact --on-acts pos.wact [--out FILE] [--desc DESC] [--op-rank 8] [--alpha-range MIN:MAX:DEF]
//!   rosetta-hub audit-skill     --map target.wmap --skill skill.wskl --oracle off.wact on.wact
//!   rosetta-hub audit-unmapped  --acts a.wact,b.wact,... [--n-train 192] [--peel 12,24,48] [--k-new 16] [--depth 0.70]

#![forbid(unsafe_code)]

use std::collections::hash_map::RandomState;
use std::env;
use std::fs;
use std::hash::{BuildHasher, Hasher};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{self, Command};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::formats::{
    MAX_ARCHIVE_FILE_BYTES, MAX_WACT_FILE_BYTES, WACT_MAGIC, WHUB_MAGIC, WMAP_MAGIC, WSKL_MAGIC,
    WactArchive, WhubArchive, WmapArchive, WsklArchive, anchors_fingerprint, read_file_capped,
};
use crate::hub::{
    DEFAULT_DEPTH_FRACS, audit_unmapped_space, build_universal_hub, decode_skill,
    map_model_to_hub, map_skill_with_diagnostics,
};

fn usage() -> ! {
    eprintln!(
        "Rosetta Hub CLI (Apache-2.0 | Zero External Crates | github.com/weightz-ai/rosetta-hub)\n\n\
         Everyday Commands:\n  \
           run <skill>      --model <hf_id_or_dir> --prompt <text> [--alpha X] [--compare] [--map FILE]\n  \
           monitor <skill>  --model <hf_id_or_dir> --prompt <text> [--map FILE]\n  \
           map model <model> [--hub FILE] [--anchors FILE] [--out FILE] [--n-train 192]\n  \
           map skill <name>  --model <model> --prompts <file> --instruction <sys> [--baseline <sys>] [--desc DESC] [--out FILE]\n  \
           list              [--library DIR]\n  \
           inspect           <file.whub|wmap|wskl>\n\n\
         Advanced / Diagnostic Commands:\n  \
           build-hub         --acts a.wact,b.wact,... --anchors anchors_v1.txt --out hub.whub [--id ID] [--rank 48]\n  \
           map model         --acts model.wact [--hub FILE] [--out FILE] [--n-train 192]\n  \
           map skill <name>  --map teacher.wmap --off-acts neg.wact --on-acts pos.wact [--out FILE] [--desc DESC] [--op-rank 8] [--alpha-range MIN:MAX:DEF]\n  \
           audit-skill       --map target.wmap --skill skill.wskl --oracle off.wact on.wact\n  \
           audit-unmapped    --acts a.wact,b.wact,... [--n-train 192] [--peel 12,24,48] [--k-new 16] [--depth 0.70]"
    );
    process::exit(2);
}

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> &'a str {
    *i += 1;
    match args.get(*i) {
        Some(v) => v.as_str(),
        None => {
            eprintln!("Error: missing value for {flag}");
            process::exit(2);
        }
    }
}

/// Resolve the trusted Rosetta Hub install root (for executing `python/rosetta_torch.py` and `.venv`).
/// Checks `ROSETTA_HOME` -> `current_exe()` ancestors ONLY — never executes code from an arbitrary CWD.
fn find_install_root() -> Result<PathBuf, String> {
    if let Ok(home) = env::var("ROSETTA_HOME") {
        let p = PathBuf::from(home);
        if p.join("python/rosetta_torch.py").is_file() {
            return Ok(p);
        }
    }
    if let Ok(exe) = env::current_exe() {
        let exe_canon = fs::canonicalize(&exe).unwrap_or(exe);
        for anc in exe_canon.ancestors().skip(1) {
            if anc.join("python/rosetta_torch.py").is_file() {
                return Ok(anc.to_path_buf());
            }
        }
    }
    Err(
        "Could not locate Rosetta Hub install root (`python/rosetta_torch.py`). Set ROSETTA_HOME to your rosetta-hub installation directory."
            .to_string(),
    )
}

/// Resolve the library data root (`library/hubs`, `library/maps`, `library/skills`).
/// Checks `ROSETTA_HOME` -> `current_exe()` ancestors -> fallback to CWD for data files only.
fn find_library_root() -> PathBuf {
    if let Ok(home) = env::var("ROSETTA_HOME") {
        let p = PathBuf::from(home);
        if p.join("library").is_dir() {
            return p;
        }
    }
    if let Ok(exe) = env::current_exe() {
        let exe_canon = fs::canonicalize(&exe).unwrap_or(exe);
        for anc in exe_canon.ancestors().skip(1) {
            if anc.join("library").is_dir() {
                return anc.to_path_buf();
            }
        }
    }
    if let Ok(cwd) = env::current_dir()
        && cwd.join("library").is_dir()
    {
        return cwd;
    }
    env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn find_python_exe(install_root: &Path) -> Result<PathBuf, String> {
    if let Ok(py) = env::var("ROSETTA_PYTHON") {
        return Ok(PathBuf::from(py));
    }
    let candidates = [
        install_root.join(".venv/Scripts/python.exe"),
        install_root.join(".venv/bin/python"),
        PathBuf::from("python3"),
        PathBuf::from("python"),
    ];
    for cand in candidates {
        if let Ok(st) = Command::new(&cand).arg("--version").output()
            && st.status.success()
        {
            return Ok(cand);
        }
    }
    Err(
        "Could not find a working Python interpreter. Set ROSETTA_PYTHON or install Python 3 with torch & transformers."
            .to_string(),
    )
}

/// Strip ASCII and Unicode C0/C1 control characters (including ANSI ESC sequences) before printing
/// untrusted metadata to a terminal.
fn sanitize_terminal(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch.is_control() {
            if matches!(ch, '\n' | '\r' | '\t') {
                out.push(' ');
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn norm_key(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn slugify_nonempty(s: &str) -> Result<String, String> {
    let base = s.rsplit(['/', '\\']).next().unwrap_or(s);
    let mut out = String::new();
    let mut prev_sep = false;
    for ch in base.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if !prev_sep && !out.is_empty() {
            out.push('_');
            prev_sep = true;
        }
    }
    let trimmed = out.trim_matches('_').to_string();
    if trimmed.is_empty() {
        return Err(format!(
            "Cannot derive a valid filename slug from {:?}; pass an explicit --out path or ASCII name.",
            sanitize_terminal(s)
        ));
    }
    Ok(trimmed)
}

fn model_tail(model_arg: &str) -> &str {
    model_arg
        .trim_end_matches(['/', '\\'])
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(model_arg)
}

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Private per-run temporary directory (`0700` on Unix) that is atomically created via `create_dir`
/// (preventing `/tmp` symlink races) and automatically removed on drop, even on error.
struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Result<Self, String> {
        let base = env::temp_dir();
        let pid = process::id();
        for _ in 0..32 {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let mut h = RandomState::new().build_hasher();
            h.write_u128(nanos);
            h.write_u32(pid);
            h.write_u64(seq);
            let rnd = h.finish();
            let dir = base.join(format!("rosetta_hub_{tag}_{pid}_{rnd:016x}"));
            #[allow(unused_mut)]
            let mut builder = fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            match builder.create(&dir) {
                Ok(()) => return Ok(Self { path: dir }),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(format!("create temp dir {:?}: {e}", dir)),
            }
        }
        Err("Failed to allocate unique private temporary directory".to_string())
    }

    fn file(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn run_torch_bridge(args: &[String]) -> Result<(), String> {
    let install_root = find_install_root()?;
    let py = find_python_exe(&install_root)?;
    let script = install_root.join("python/rosetta_torch.py");
    let status = Command::new(&py)
        .arg(&script)
        .args(args)
        .status()
        .map_err(|e| format!("Failed to invoke {:?}: {e}", py))?;
    if !status.success() {
        return Err(format!(
            "PyTorch backend exited with status {}",
            status.code().unwrap_or(1)
        ));
    }
    Ok(())
}

fn resolve_skill_path(root: &Path, skill_arg: &str) -> Result<PathBuf, String> {
    let direct = PathBuf::from(skill_arg);
    if direct.is_file() {
        return Ok(direct);
    }
    let skills_dir = root.join("library/skills");
    let target_norm = norm_key(skill_arg);
    let mut available = Vec::new();
    if let Ok(entries) = fs::read_dir(&skills_dir) {
        for ent in entries.flatten() {
            let p = ent.path();
            if p.extension().and_then(|e| e.to_str()) != Some("wskl") {
                continue;
            }
            if let Ok(skl) = WsklArchive::read_from_file(&p) {
                let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("");
                available.push(sanitize_terminal(&skl.skill_name));
                if norm_key(&skl.skill_name) == target_norm || norm_key(stem) == target_norm {
                    return Ok(p);
                }
            }
        }
    }
    available.sort();
    Err(format!(
        "Skill '{}' not found (checked path and {:?}). Available skills: {}",
        sanitize_terminal(skill_arg),
        skills_dir,
        if available.is_empty() {
            "(none)".to_string()
        } else {
            available.join(", ")
        }
    ))
}

fn resolve_map_path(
    root: &Path,
    model_arg: &str,
    explicit_map: Option<&Path>,
) -> Result<PathBuf, String> {
    if let Some(m) = explicit_map {
        if m.is_file() {
            return Ok(m.to_path_buf());
        }
        return Err(format!("Map file not found: {:?}", m));
    }
    let maps_dir = root.join("library/maps");
    let want_full = norm_key(model_arg);
    let want_tail = norm_key(model_tail(model_arg));
    let mut available = Vec::new();
    if let Ok(entries) = fs::read_dir(&maps_dir) {
        for ent in entries.flatten() {
            let p = ent.path();
            if p.extension().and_then(|e| e.to_str()) != Some("wmap") {
                continue;
            }
            if let Ok(m) = WmapArchive::read_from_file(&p) {
                available.push(sanitize_terminal(&m.model_name));
                let mk = norm_key(&m.model_name);
                let stem = norm_key(p.file_stem().and_then(|s| s.to_str()).unwrap_or(""));
                if mk == want_tail
                    || mk == want_full
                    || stem == want_tail
                    || stem == format!("{want_tail}v1")
                {
                    return Ok(p);
                }
            }
        }
    }
    available.sort();
    let safe_model = sanitize_terminal(model_arg);
    Err(format!(
        "No map (.wmap) found for model '{}' in {:?}.\n  \
         Mapped models currently available: {}\n  \
         Map this model in seconds with: rosetta-hub map model {}",
        safe_model,
        maps_dir,
        if available.is_empty() {
            "(none)".to_string()
        } else {
            available.join(", ")
        },
        safe_model
    ))
}

fn cmd_run_or_monitor(is_monitor: bool, args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        usage();
    }
    let root = find_library_root();
    let skill_arg = &args[0];
    let mut model_arg: Option<String> = None;
    let mut prompt_arg: Option<String> = None;
    let mut map_arg: Option<PathBuf> = None;
    let mut sys_prompt: Option<String> = None;
    let mut alpha: Option<String> = None;
    let mut compare = false;
    let mut max_new_tokens: Option<String> = None;
    let mut temperature: Option<String> = None;
    let mut device: Option<String> = None;
    let mut dtype: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => model_arg = Some(next_val(args, &mut i, "--model").to_string()),
            "--prompt" => prompt_arg = Some(next_val(args, &mut i, "--prompt").to_string()),
            "--map" => map_arg = Some(PathBuf::from(next_val(args, &mut i, "--map"))),
            "--sys-prompt" => {
                sys_prompt = Some(next_val(args, &mut i, "--sys-prompt").to_string())
            }
            "--alpha" => alpha = Some(next_val(args, &mut i, "--alpha").to_string()),
            "--compare" => compare = true,
            "--max-new-tokens" => {
                max_new_tokens = Some(next_val(args, &mut i, "--max-new-tokens").to_string())
            }
            "--temperature" => {
                temperature = Some(next_val(args, &mut i, "--temperature").to_string())
            }
            "--device" => device = Some(next_val(args, &mut i, "--device").to_string()),
            "--dtype" => dtype = Some(next_val(args, &mut i, "--dtype").to_string()),
            other => return Err(format!("Unknown flag: {other}")),
        }
        i += 1;
    }

    let model = model_arg.ok_or("--model <hf_id_or_dir> is required")?;
    let prompt = prompt_arg.ok_or("--prompt <text> is required")?;
    let skill_path = resolve_skill_path(&root, skill_arg)?;
    let map_path = resolve_map_path(&root, &model, map_arg.as_deref())?;

    let mut py_args = vec![
        if is_monitor { "monitor" } else { "run" }.to_string(),
        format!("--model={model}"),
        format!("--map={}", map_path.to_string_lossy()),
        format!("--skill={}", skill_path.to_string_lossy()),
        format!("--prompt={prompt}"),
    ];
    if let Some(sp) = sys_prompt {
        py_args.push(format!("--sys-prompt={sp}"));
    }
    if !is_monitor {
        if let Some(a) = alpha {
            py_args.push(format!("--alpha={a}"));
        }
        if compare {
            py_args.push("--compare".to_string());
        }
        if let Some(t) = temperature {
            py_args.push(format!("--temperature={t}"));
        }
    }
    if let Some(m) = max_new_tokens {
        py_args.push(format!("--max-new-tokens={m}"));
    }
    if let Some(d) = device {
        py_args.push(format!("--device={d}"));
    }
    if let Some(dt) = dtype {
        py_args.push(format!("--dtype={dt}"));
    }

    run_torch_bridge(&py_args)
}

fn cmd_map_model(args: &[String]) -> Result<(), String> {
    let root = find_library_root();
    let mut model_pos: Option<String> = None;
    let mut hub_path = root.join("library/hubs/hub_v1.whub");
    let mut anchors_path = root.join("library/anchors_v1.txt");
    let mut acts_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut n_train = 192usize;
    let mut device: Option<String> = None;
    let mut dtype: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--hub" => hub_path = PathBuf::from(next_val(args, &mut i, "--hub")),
            "--anchors" => anchors_path = PathBuf::from(next_val(args, &mut i, "--anchors")),
            "--acts" => acts_path = Some(PathBuf::from(next_val(args, &mut i, "--acts"))),
            "--out" => out_path = Some(PathBuf::from(next_val(args, &mut i, "--out"))),
            "--n-train" => {
                n_train = next_val(args, &mut i, "--n-train")
                    .parse()
                    .map_err(|_| "Invalid --n-train")?;
            }
            "--device" => device = Some(next_val(args, &mut i, "--device").to_string()),
            "--dtype" => dtype = Some(next_val(args, &mut i, "--dtype").to_string()),
            s if !s.starts_with("--") && model_pos.is_none() => model_pos = Some(s.to_string()),
            other => return Err(format!("Unknown map model argument: {other}")),
        }
        i += 1;
    }

    let hub = WhubArchive::read_from_file(&hub_path)?;
    let arch = if let Some(ap) = acts_path {
        WactArchive::read_from_file(&ap)?
    } else {
        let model = model_pos
            .as_deref()
            .ok_or("Provide a model ID/path (`rosetta-hub map model <model>`) or `--acts <file.wact>`")?;
        let tmp_dir = TempDirGuard::new("map_model")?;
        let tmp = tmp_dir.file("anchors.wact");
        println!(
            "Capturing internal map coordinates for '{}' (no training)...",
            sanitize_terminal(model)
        );
        let mut py_args = vec![
            "capture".to_string(),
            format!("--model={model}"),
            format!("--prompts={}", anchors_path.to_string_lossy()),
            format!("--out={}", tmp.to_string_lossy()),
        ];
        if let Some(d) = device {
            py_args.push(format!("--device={d}"));
        }
        if let Some(dt) = dtype {
            py_args.push(format!("--dtype={dt}"));
        }
        run_torch_bridge(&py_args)?;
        WactArchive::read_from_file(&tmp)?
        // `tmp_dir` drops here and removes the private temp directory automatically!
    };

    let wmap = map_model_to_hub(&hub, &arch, n_train)?;

    let final_out = match out_path {
        Some(p) => p,
        None => {
            let slug = slugify_nonempty(&wmap.model_name)?;
            root.join(format!("library/maps/{slug}_v1.wmap"))
        }
    };
    let written = wmap.write_to_file(&final_out)?;

    println!(
        "\nMapped Model: {} ({}L, d={}) -> Hub '{}' (k={}, {} anchors):",
        sanitize_terminal(&wmap.model_name),
        wmap.n_layers_model,
        wmap.hidden_dim,
        sanitize_terminal(&wmap.hub_id),
        wmap.rank_k,
        hub.n_anchors
    );
    for sl in &wmap.slices {
        println!(
            "  depth {:2.0}% -> Layer {:2}/{} | CKA = {:.4} | Held-out Retrieval: Top-1 = {:5.1}%, Top-5 = {:5.1}% | rms = {:.2}",
            sl.depth_frac * 100.0,
            sl.layer_idx,
            wmap.n_layers_model - 1,
            sl.cka_score,
            sl.heldout_top1_pct,
            sl.heldout_top5_pct,
            sl.rms
        );
    }
    println!(
        "  SAVED {:?}: {:.1} KB (CRC-32 verified!)",
        final_out,
        written as f64 / 1e3
    );
    Ok(())
}

fn cmd_map_skill(args: &[String]) -> Result<(), String> {
    let root = find_library_root();
    let mut name_pos: Option<String> = None;
    let mut model_arg: Option<String> = None;
    let mut map_path: Option<PathBuf> = None;
    let mut prompts_path: Option<PathBuf> = None;
    let mut baseline_sys: Option<String> = None;
    let mut instruction_sys: Option<String> = None;
    let mut off_acts: Option<PathBuf> = None;
    let mut on_acts: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut desc = String::new();
    let mut op_rank = 8usize;
    let mut alpha_min = 0.4f32;
    let mut alpha_max = 1.2f32;
    let mut alpha_def = 0.8f32;
    let mut device: Option<String> = None;
    let mut dtype: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--name" => name_pos = Some(next_val(args, &mut i, "--name").to_string()),
            "--model" => model_arg = Some(next_val(args, &mut i, "--model").to_string()),
            "--map" => map_path = Some(PathBuf::from(next_val(args, &mut i, "--map"))),
            "--prompts" => prompts_path = Some(PathBuf::from(next_val(args, &mut i, "--prompts"))),
            "--baseline" => baseline_sys = Some(next_val(args, &mut i, "--baseline").to_string()),
            "--instruction" => {
                instruction_sys = Some(next_val(args, &mut i, "--instruction").to_string())
            }
            "--off-acts" | "--neg" => {
                off_acts = Some(PathBuf::from(next_val(args, &mut i, "--off-acts")))
            }
            "--on-acts" | "--pos" => {
                on_acts = Some(PathBuf::from(next_val(args, &mut i, "--on-acts")))
            }
            "--out" => out_path = Some(PathBuf::from(next_val(args, &mut i, "--out"))),
            "--desc" => desc = next_val(args, &mut i, "--desc").to_string(),
            "--op-rank" => {
                op_rank = next_val(args, &mut i, "--op-rank")
                    .parse()
                    .map_err(|_| "Invalid --op-rank")?;
            }
            "--alpha-range" => {
                let raw = next_val(args, &mut i, "--alpha-range");
                let parts: Vec<f32> = raw
                    .split(':')
                    .map(|p| p.parse::<f32>().map_err(|_| "Invalid --alpha-range"))
                    .collect::<Result<_, _>>()?;
                if parts.len() != 3 || !parts.iter().all(|v| v.is_finite()) {
                    return Err(
                        "--alpha-range expects finite min:max:default (e.g. 0.4:1.2:0.8)"
                            .to_string(),
                    );
                }
                if parts[0] > parts[1] {
                    return Err("--alpha-range requires min <= max".to_string());
                }
                alpha_min = parts[0];
                alpha_max = parts[1];
                alpha_def = parts[2];
            }
            "--device" => device = Some(next_val(args, &mut i, "--device").to_string()),
            "--dtype" => dtype = Some(next_val(args, &mut i, "--dtype").to_string()),
            s if !s.starts_with("--") && name_pos.is_none() => name_pos = Some(s.to_string()),
            other => return Err(format!("Unknown map skill flag: {other}")),
        }
        i += 1;
    }

    let skill_name = name_pos.ok_or("Provide a skill name (`rosetta-hub map skill <name> ...`)")?;
    let (teacher_map_path, neg, pos) = if let (Some(oa), Some(na)) = (off_acts, on_acts) {
        let mp = map_path.ok_or("--map <teacher.wmap> is required with --off-acts / --on-acts")?;
        (
            mp,
            WactArchive::read_from_file(&oa)?,
            WactArchive::read_from_file(&na)?,
        )
    } else {
        let model = model_arg
            .as_deref()
            .ok_or("--model <hf_id_or_dir> is required (or pass --map + --off-acts + --on-acts)")?;
        let prompts = prompts_path.ok_or("--prompts <file.txt> is required")?;
        let instruction =
            instruction_sys.ok_or("--instruction <how the model should respond> is required")?;
        let mp = resolve_map_path(&root, model, map_path.as_deref())?;

        let tmp_dir = TempDirGuard::new("map_skill")?;
        let tmp_base = tmp_dir.file("baseline.wact");
        let tmp_inst = tmp_dir.file("instruction.wact");
        if baseline_sys.is_some() {
            println!(
                "Step 1/2: Capturing custom --baseline pass on '{}'...",
                sanitize_terminal(model)
            );
        } else {
            println!(
                "Step 1/2: Capturing normal default behavior on '{}'...",
                sanitize_terminal(model)
            );
        }
        let mut a1 = vec![
            "capture".to_string(),
            format!("--model={model}"),
            format!("--prompts={}", prompts.to_string_lossy()),
            format!("--out={}", tmp_base.to_string_lossy()),
        ];
        if let Some(ref base) = baseline_sys {
            a1.push(format!("--sys-prompt={base}"));
        }
        if let Some(ref d) = device {
            a1.push(format!("--device={d}"));
        }
        if let Some(ref dt) = dtype {
            a1.push(format!("--dtype={dt}"));
        }
        run_torch_bridge(&a1)?;

        println!(
            "Step 2/2: Capturing target --instruction pass on '{}'...",
            sanitize_terminal(model)
        );
        let mut a2 = vec![
            "capture".to_string(),
            format!("--model={model}"),
            format!("--prompts={}", prompts.to_string_lossy()),
            format!("--sys-prompt={instruction}"),
            format!("--out={}", tmp_inst.to_string_lossy()),
        ];
        if let Some(ref d) = device {
            a2.push(format!("--device={d}"));
        }
        if let Some(ref dt) = dtype {
            a2.push(format!("--dtype={dt}"));
        }
        run_torch_bridge(&a2)?;

        let n_arch = WactArchive::read_from_file(&tmp_base)?;
        let p_arch = WactArchive::read_from_file(&tmp_inst)?;
        (mp, n_arch, p_arch)
        // `tmp_dir` drops here and cleans up both temp snapshots automatically even on error!
    };

    let teacher_map = WmapArchive::read_from_file(&teacher_map_path)?;
    let (wskl, diags) = map_skill_with_diagnostics(
        &teacher_map,
        &neg,
        &pos,
        &skill_name,
        &desc,
        op_rank,
        alpha_min,
        alpha_max,
        alpha_def,
    )?;

    let final_out = match out_path {
        Some(p) => p,
        None => {
            let slug = slugify_nonempty(&wskl.skill_name)?;
            root.join(format!("library/skills/{slug}_v1.wskl"))
        }
    };
    let written = wskl.write_to_file(&final_out)?;

    println!(
        "Mapped Portable Skill '{}' from {} onto Hub '{}' (k={}, op_rank={}, alpha={:.1}..{:.1} [def {:.1}])",
        sanitize_terminal(&wskl.skill_name),
        sanitize_terminal(&wskl.source_model),
        sanitize_terminal(&wskl.hub_id),
        wskl.rank_k,
        wskl.op_rank,
        wskl.safe_alpha_min,
        wskl.safe_alpha_max,
        wskl.default_alpha
    );
    let mut mean_cos = 0.0f64;
    for d in &diags {
        mean_cos += d.hub_capture_cos;
        println!(
            "  depth {:2.0}% (L{:2}) | Hub Capture = {:5.1}% (cos {:.3}) | Unmapped = {:5.1}% | rel_strength = {:.3}",
            d.depth_frac * 100.0,
            d.layer_idx,
            d.hub_capture_pct,
            d.hub_capture_cos,
            d.neg_residual_pct,
            d.rel_bias_strength
        );
    }
    mean_cos /= diags.len().max(1) as f64;
    if mean_cos < 0.25 {
        println!(
            "  [WARN] Low Hub coverage (mean cos {:.3}): most of this behavior sits in unmapped space outside this Hub.",
            mean_cos
        );
    }
    println!(
        "  SAVED {:?}: {:.1} KB (portable cross-model Skill, CRC-32 verified!)",
        final_out,
        written as f64 / 1e3
    );
    Ok(())
}

fn cmd_map(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        usage();
    }
    match args[0].as_str() {
        "model" => cmd_map_model(&args[1..]),
        "skill" => cmd_map_skill(&args[1..]),
        _ => cmd_map_model(args),
    }
}

fn cmd_list(args: &[String]) -> Result<(), String> {
    let root = find_library_root();
    let mut lib_dir = root.join("library");
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--library" => lib_dir = PathBuf::from(next_val(args, &mut i, "--library")),
            other => return Err(format!("Unknown list flag: {other}")),
        }
        i += 1;
    }

    println!("=== ROSETTA HUB LIBRARY ({:?}) ===\n", lib_dir);
    println!("Hubs:");
    if let Ok(entries) = fs::read_dir(lib_dir.join("hubs")) {
        let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        paths.sort();
        for p in paths {
            if p.extension().and_then(|e| e.to_str()) == Some("whub")
                && let Ok(h) = WhubArchive::read_from_file(&p)
            {
                println!(
                    "  • {}  ({} anchors, k={}, ref models: {})",
                    sanitize_terminal(&h.hub_id),
                    h.n_anchors,
                    h.rank_k,
                    sanitize_terminal(&h.ref_models)
                );
            }
        }
    }

    println!("\nMapped Models (library/maps/*.wmap):");
    if let Ok(entries) = fs::read_dir(lib_dir.join("maps")) {
        let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        paths.sort();
        for p in paths {
            if p.extension().and_then(|e| e.to_str()) == Some("wmap")
                && let Ok(m) = WmapArchive::read_from_file(&p)
            {
                let peak_cka = m
                    .slices
                    .iter()
                    .map(|s| s.cka_score)
                    .fold(0.0f32, f32::max);
                println!(
                    "  • {:<28} ({:2}L, d={:4}, peak CKA={:.3})  [{:?}]",
                    sanitize_terminal(&m.model_name),
                    m.n_layers_model,
                    m.hidden_dim,
                    peak_cka,
                    p.file_name().unwrap_or_default()
                );
            }
        }
    }

    println!("\nPortable Skills (library/skills/*.wskl):");
    if let Ok(entries) = fs::read_dir(lib_dir.join("skills")) {
        let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        paths.sort();
        for p in paths {
            if p.extension().and_then(|e| e.to_str()) == Some("wskl")
                && let Ok(s) = WsklArchive::read_from_file(&p)
            {
                println!(
                    "  • {:<25} (default alpha={:.1}) — {}",
                    sanitize_terminal(&s.skill_name),
                    s.default_alpha,
                    sanitize_terminal(&s.description)
                );
            }
        }
    }
    Ok(())
}

fn cmd_build_hub(args: &[String]) -> Result<(), String> {
    let mut act_paths: Vec<PathBuf> = Vec::new();
    let mut anchors_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut hub_id = String::from("rosetta-hub-v1");
    let mut rank_k = 48usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--acts" => {
                let raw = next_val(args, &mut i, "--acts");
                for p in raw.split(',') {
                    if !p.trim().is_empty() {
                        act_paths.push(PathBuf::from(p.trim()));
                    }
                }
            }
            "--anchors" => anchors_path = Some(PathBuf::from(next_val(args, &mut i, "--anchors"))),
            "--out" => out_path = Some(PathBuf::from(next_val(args, &mut i, "--out"))),
            "--id" => hub_id = next_val(args, &mut i, "--id").to_string(),
            "--rank" => {
                rank_k = next_val(args, &mut i, "--rank")
                    .parse()
                    .map_err(|_| "Invalid --rank")?;
            }
            other => return Err(format!("Unknown build-hub flag: {other}")),
        }
        i += 1;
    }

    let anchors_path = anchors_path.ok_or("--anchors is required")?;
    let out_path = out_path.ok_or("--out is required")?;
    let raw_anchors =
        fs::read_to_string(&anchors_path).map_err(|e| format!("read {:?}: {e}", anchors_path))?;
    let (anc_crc, n_anc_lines) = anchors_fingerprint(&raw_anchors);

    let mut archs = Vec::with_capacity(act_paths.len());
    for p in &act_paths {
        archs.push(WactArchive::read_from_file(p)?);
    }
    let refs: Vec<&WactArchive> = archs.iter().collect();
    println!(
        "Building Universal Hub '{}' (k={}, anchors={} [CRC 0x{:08x}], {} reference models)...",
        sanitize_terminal(&hub_id),
        rank_k,
        n_anc_lines,
        anc_crc,
        refs.len()
    );
    let hub = build_universal_hub(&hub_id, anc_crc, &refs, rank_k, &DEFAULT_DEPTH_FRACS)?;
    let written = hub.write_to_file(&out_path)?;
    println!(
        "  SAVED {:?}: {:.1} KB ({} depth slices x [{} anchors x {} dims], CRC-32 verified!)",
        out_path,
        written as f64 / 1e3,
        hub.slices.len(),
        hub.n_anchors,
        hub.rank_k
    );
    Ok(())
}

fn cmd_audit_skill(args: &[String]) -> Result<(), String> {
    let mut map_path: Option<PathBuf> = None;
    let mut skill_path: Option<PathBuf> = None;
    let mut bias_w = 1.0f64;
    let mut oracle_paths: Option<(PathBuf, PathBuf)> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--map" => map_path = Some(PathBuf::from(next_val(args, &mut i, "--map"))),
            "--skill" => skill_path = Some(PathBuf::from(next_val(args, &mut i, "--skill"))),
            "--bias-w" => {
                bias_w = next_val(args, &mut i, "--bias-w")
                    .parse()
                    .map_err(|_| "Invalid --bias-w")?;
                if !bias_w.is_finite() {
                    return Err("--bias-w must be a finite number".to_string());
                }
            }
            "--oracle" => {
                let p1 = PathBuf::from(next_val(args, &mut i, "--oracle <off>"));
                let p2 = PathBuf::from(next_val(args, &mut i, "--oracle <on>"));
                oracle_paths = Some((p1, p2));
            }
            other => return Err(format!("Unknown audit-skill flag: {other}")),
        }
        i += 1;
    }

    let wmap = WmapArchive::read_from_file(&map_path.ok_or("--map is required")?)?;
    let wskl = WsklArchive::read_from_file(&skill_path.ok_or("--skill is required")?)?;
    let oracle_loaded = match oracle_paths {
        Some((p1, p2)) => Some((
            WactArchive::read_from_file(&p1)?,
            WactArchive::read_from_file(&p2)?,
        )),
        None => None,
    };
    let oracle_ref = oracle_loaded.as_ref().map(|(a, b)| (a, b));

    let (decoded, audit) = decode_skill(&wmap, &wskl, bias_w, oracle_ref)?;

    println!(
        "\nDecoded '{}' [from {}] -> {} in memory (d={}, {} target layers, safe alpha {:.2}..{:.2} [def {:.2}]):",
        sanitize_terminal(&decoded.skill_name),
        sanitize_terminal(&decoded.source_model),
        sanitize_terminal(&decoded.target_model),
        decoded.hidden_dim,
        decoded.ops.len(),
        wskl.safe_alpha_min,
        wskl.safe_alpha_max,
        decoded.default_alpha
    );
    if !audit.is_empty() {
        let mut best_row = &audit[0];
        for row in &audit {
            if row.oracle_bias_cos > best_row.oracle_bias_cos {
                best_row = row;
            }
            println!(
                "  Layer {:2} (depth {:2.0}%) | HIDDEN-ORACLE bias = {:+.4} ({:+.1}σ) | state-dep op = {:+.4} ({:+.1}σ)",
                row.layer_idx,
                row.depth_frac * 100.0,
                row.oracle_bias_cos,
                row.oracle_bias_sigma,
                row.oracle_op_cos,
                row.oracle_op_sigma
            );
        }
        println!(
            "  PEAK HIDDEN-ORACLE: Layer {} = {:+.4} ({:+.1}σ above random chance!)",
            best_row.layer_idx, best_row.oracle_bias_cos, best_row.oracle_bias_sigma
        );
    }
    Ok(())
}

fn cmd_audit_unmapped(args: &[String]) -> Result<(), String> {
    let mut act_paths: Vec<PathBuf> = Vec::new();
    let mut n_train = 192usize;
    let mut peels: Vec<usize> = vec![12, 24, 48];
    let mut k_new = 16usize;
    let mut depth_frac = 0.70f32;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--acts" => {
                let raw = next_val(args, &mut i, "--acts");
                for p in raw.split(',') {
                    if !p.trim().is_empty() {
                        act_paths.push(PathBuf::from(p.trim()));
                    }
                }
            }
            "--n-train" => {
                n_train = next_val(args, &mut i, "--n-train")
                    .parse()
                    .map_err(|_| "Invalid --n-train")?;
            }
            "--peel" => {
                peels = next_val(args, &mut i, "--peel")
                    .split(',')
                    .map(|s| s.trim().parse::<usize>().map_err(|_| "Invalid --peel list"))
                    .collect::<Result<_, _>>()?;
            }
            "--k-new" => {
                k_new = next_val(args, &mut i, "--k-new")
                    .parse()
                    .map_err(|_| "Invalid --k-new")?;
            }
            "--depth" => {
                depth_frac = next_val(args, &mut i, "--depth")
                    .parse()
                    .map_err(|_| "Invalid --depth")?;
                if !depth_frac.is_finite() || !(0.0..=1.0).contains(&depth_frac) {
                    return Err("--depth must be a finite fraction in 0.0..=1.0".to_string());
                }
            }
            other => return Err(format!("Unknown audit-unmapped flag: {other}")),
        }
        i += 1;
    }

    let mut archs = Vec::with_capacity(act_paths.len());
    for p in &act_paths {
        archs.push(WactArchive::read_from_file(p)?);
    }
    let refs: Vec<&WactArchive> = archs.iter().collect();
    let n_total = refs.iter().map(|a| a.n_prompts).min().unwrap_or(0);
    let n_test = n_total.saturating_sub(n_train);

    println!("\n=========================================================================");
    println!(
        "  UNMAPPED-SPACE AUDIT / NEGATIVE OF THE HIGHWAYS ({} Models | {} train / {} UNSEEN)",
        refs.len(),
        n_train,
        n_test
    );
    println!("=========================================================================");
    for &p_k in &peels {
        let rep = audit_unmapped_space(&refs, n_train, p_k, k_new, depth_frac)?;
        println!(
            "\n[Erase Top {:2} Axes -> {:4.1}% held-out variance erased | Discover {} new unmapped axes]",
            rep.k_erased, rep.mean_erased_var_pct, rep.k_new
        );
        for (a, b, cf, cn) in &rep.pair_ckas {
            println!(
                "  {:<26} <-> {:<26} | Full CKA: {:.4} -> UNMAPPED: {:.4}",
                sanitize_terminal(a),
                sanitize_terminal(b),
                cf,
                cn
            );
        }
        println!(
            "  SUMMARY: Mean Unmapped-CKA = {:.4} | Unmapped-Only Retrieval: Top-1 = {:4.1}%, Top-5 = {:4.1}% (random Top-1 = {:.1}%)",
            rep.mean_neg_heldout_cka,
            rep.mean_neg_top1_pct,
            rep.mean_neg_top5_pct,
            100.0 / n_test.max(1) as f64
        );
    }
    Ok(())
}

fn cmd_inspect(path: &Path) -> Result<(), String> {
    let mut magic = [0u8; 4];
    {
        let mut f = fs::File::open(path).map_err(|e| format!("open {:?}: {e}", path))?;
        f.read_exact(&mut magic)
            .map_err(|_| "File too small (< 4 bytes)".to_string())?;
    }
    let cap = if &magic == WACT_MAGIC {
        MAX_WACT_FILE_BYTES
    } else {
        MAX_ARCHIVE_FILE_BYTES
    };
    let bytes = read_file_capped(path, cap)?;
    match &magic {
        m if m == WHUB_MAGIC => {
            let h = WhubArchive::from_bytes(&bytes)?;
            println!(
                "WHUB v1 (CRC-32 OK | {:.1} KB)\n  hub_id:     {}\n  anchors:    {} (CRC 0x{:08x})\n  rank_k:     {}\n  ref_models: {}\n  slices:     {}",
                bytes.len() as f64 / 1e3,
                sanitize_terminal(&h.hub_id),
                h.n_anchors,
                h.anchors_crc32,
                h.rank_k,
                sanitize_terminal(&h.ref_models),
                h.slices
                    .iter()
                    .map(|s| format!("{:.0}%", s.depth_frac * 100.0))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
        m if m == WMAP_MAGIC => {
            let a = WmapArchive::from_bytes(&bytes)?;
            println!(
                "WMAP v1 (CRC-32 OK | {:.1} KB)\n  model:      {} ({} layers, d={})\n  hub_id:     {} (anchors CRC 0x{:08x}, k={})",
                bytes.len() as f64 / 1e3,
                sanitize_terminal(&a.model_name),
                a.n_layers_model,
                a.hidden_dim,
                sanitize_terminal(&a.hub_id),
                a.anchors_crc32,
                a.rank_k
            );
            for sl in &a.slices {
                println!(
                    "  slice {:2.0}% -> Layer {:2} | CKA={:.4} | Held-out Top-1={:5.1}%, Top-5={:5.1}% | rms={:.2}",
                    sl.depth_frac * 100.0,
                    sl.layer_idx,
                    sl.cka_score,
                    sl.heldout_top1_pct,
                    sl.heldout_top5_pct,
                    sl.rms
                );
            }
        }
        m if m == WSKL_MAGIC => {
            let c = WsklArchive::from_bytes(&bytes)?;
            println!(
                "WSKL v1 (CRC-32 OK | {:.1} KB)\n  skill:      {}\n  desc:       {}\n  source:     {}\n  hub_id:     {} (anchors CRC 0x{:08x}, k={}, op_rank={})\n  safe_alpha: {:.2}..{:.2} (default {:.2})\n  slices:     {}",
                bytes.len() as f64 / 1e3,
                sanitize_terminal(&c.skill_name),
                sanitize_terminal(&c.description),
                sanitize_terminal(&c.source_model),
                sanitize_terminal(&c.hub_id),
                c.anchors_crc32,
                c.rank_k,
                c.op_rank,
                c.safe_alpha_min,
                c.safe_alpha_max,
                c.default_alpha,
                c.slices.len()
            );
        }
        m if m == WACT_MAGIC => {
            let w = WactArchive::from_bytes(&bytes)?;
            println!(
                "WACT v1 (CRC-32 OK | {:.2} MB)\n  model:      {}\n  shape:      [{} prompts x {} layers x {} hidden_dim]",
                bytes.len() as f64 / 1e6,
                sanitize_terminal(&w.model_name),
                w.n_prompts,
                w.n_layers,
                w.hidden_dim
            );
        }
        other => return Err(format!("Unknown file magic: {:?}", other)),
    }
    Ok(())
}

pub fn run_cli() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
    }
    let res = match args[1].as_str() {
        "run" => cmd_run_or_monitor(false, &args[2..]),
        "monitor" => cmd_run_or_monitor(true, &args[2..]),
        "map" => cmd_map(&args[2..]),
        "list" => cmd_list(&args[2..]),
        "inspect" if args.len() >= 3 => cmd_inspect(&PathBuf::from(&args[2])),
        "build-hub" => cmd_build_hub(&args[2..]),
        "audit-skill" => cmd_audit_skill(&args[2..]),
        "audit-unmapped" => cmd_audit_unmapped(&args[2..]),
        _ => usage(),
    };
    if let Err(e) = res {
        eprintln!("Error: {e}");
        process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_terminal_strips_ansi_and_control_chars() {
        let evil = "honest\x1b[31m_FAKE\x1b[0m\u{9b}2J\r\nnext";
        let clean = sanitize_terminal(evil);
        assert!(!clean.contains('\x1b'));
        assert!(!clean.contains('\u{9b}'));
        assert!(!clean.contains('\r'));
        assert!(!clean.contains('\n'));
        assert!(clean.contains("honest"));
    }

    #[test]
    fn slugify_rejects_empty_names() {
        assert!(slugify_nonempty("!!!").is_err());
        assert!(slugify_nonempty("").is_err());
        assert_eq!(
            slugify_nonempty("NousResearch/Hermes-2-Pro-Mistral-7B").unwrap(),
            "hermes_2_pro_mistral_7b"
        );
    }

    #[test]
    fn temp_dir_guard_cleans_up_on_drop() {
        let p = {
            let g = TempDirGuard::new("unit_test").unwrap();
            let f = g.file("snap.wact");
            fs::write(&f, b"test").unwrap();
            assert!(f.is_file());
            g.path.clone()
        };
        assert!(!p.exists());
    }
}
