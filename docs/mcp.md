# Synthesizer MCP server

`synth mcp` runs an MCP server that lets an AI assistant design, preview and generate Synthesizer datasets for you. It uses the stdio transport, so it runs on your machine, started by the client. An HTTP transport for remote clients such as ChatGPT is planned.

## What the assistant can do

- See what is in the workspace: saved specs, mesh files, generated datasets, recent jobs.
- Inspect your meshes: size, guessed units and up axis, and two thumbnails rendered with those settings.
- Write and validate dataset specs, starting from the built-in templates.
- Render quick previews of a spec with the labels drawn on, and show them to you.
- After you approve a preview, start full generation as a background job, report progress, cancel it, and summarise the finished dataset with labelled samples.

The server gives the assistant this recommended workflow:

1. `workspace_info` to see existing specs, assets, datasets and jobs.
2. Ask you what to detect, which cameras (fixed over the workspace and/or wrist-mounted), table or bin, how cluttered, and roughly how many images.
3. `inspect_asset` for each of your meshes. If the unit or up-axis guess is uncertain, confirm it with you: the `front` thumbnail should show the object standing the right way up.
4. `list_templates` and `get_spec_guide`, then write the spec. `save_spec` validates it.
5. `render_preview`, show you the images, and ask whether objects, clutter, lighting and camera views look right. Iterate on the spec.
6. Only after you explicitly approve: `start_generation` with `user_approved=true`, then `job_status` for progress and `dataset_summary` when it finishes.

## Setup

The server must run with the Python of the environment where Synthesizer is installed. Activate that environment and run `which python` (on Windows, `where python`), for example `/home/me/miniconda3/envs/synth/bin/python`. Use that absolute path below. Calling `python -m synthesizer.cli` with that path avoids depending on `synth` being on the client's `PATH`.

Check that rendering works first: `synth devices` should report Blender as available.

Server options:

| Option | Meaning |
|---|---|
| `--workspace DIR` | The only folder the server writes to. Default: `$SYNTH_WORKSPACE`, else `~/synth-workspace`. Created if missing. |
| `--read-dir DIR` | Extra folder the assistant may read but not write, such as a CAD library. Repeat for several folders. |

### Claude Code

```bash
claude mcp add synthesizer -- /path/to/python -m synthesizer.cli mcp --workspace ~/synth-workspace
```

- Add read-only asset folders at the end: `... mcp --workspace ~/synth-workspace --read-dir /path/to/cad-library`.
- By default the server is registered for the current project only. Add `--scope user` before the server name to make it available in all projects: `claude mcp add --scope user synthesizer -- ...`.
- Check it with `claude mcp list`, or `/mcp` inside a session.

### Claude Desktop

Add the server under `mcpServers` in `claude_desktop_config.json` (Settings > Developer > Edit Config), using absolute paths, then restart Claude Desktop:

```json
{
  "mcpServers": {
    "synthesizer": {
      "command": "/path/to/python",
      "args": [
        "-m", "synthesizer.cli", "mcp",
        "--workspace", "/home/me/synth-workspace",
        "--read-dir", "/path/to/cad-library"
      ]
    }
  }
}
```

Leave out the `--read-dir` pair if you have no extra asset folder. `command` must be an absolute path because no shell is involved. The server expands `~` in `--workspace` and `--read-dir` itself, but absolute paths are clearer.

### Other MCP clients

Cursor, VS Code, Windsurf and other clients that support local (stdio) servers use the same command: `/path/to/python` with arguments `-m synthesizer.cli mcp --workspace DIR [--read-dir DIR ...]`. Put it wherever the client lists MCP servers.

ChatGPT only connects to remote MCP servers over HTTP. That transport is not implemented yet.

## Tools

Spec names are file names without `.yaml`: letters, digits, `_` and `-`, at most 64 characters. Results are JSON text unless noted.

| Tool | What it does | Key arguments | Returns |
|---|---|---|---|
| `workspace_info` | Lists the workspace | none | Workspace path, read-only folders, specs (frames, cameras, whether previewed), mesh files under `assets/` and the read-only folders, datasets with their stats, the 5 latest jobs |
| `get_spec_guide` | Explains the spec format and conventions | `include_schema` (default true) | Plain text, plus the full JSON schema |
| `list_templates` | Returns the built-in example specs | none | Template name to YAML text |
| `inspect_asset` | Inspects a mesh file and renders it | `path`, optional `up_axis` (`y` or `z`), `unit_scale` (e.g. `0.001` for mm) | Report (vertices, faces, watertight, texture, extents, guessed units and up axis, settings used) plus 2 images: `front` and `top` |
| `create_asset_from_image` | Turns a photo of one object into `assets/<name>.glb` via the user's image-to-3D server (`$SYNTH_IMAGE_TO_3D_URL`) | `image_path`, `name`, optional `mask_path`, `size_m` (real longest side), `seed` | Asset path, model, licence, whether the scale is known, next step. Never overwrites |
| `validate_spec` | Checks spec YAML without saving | `spec_yaml` | `valid`, and either the problems or name, image count, categories and output folder |
| `save_spec` | Validates and saves `<workspace>/<name>.yaml`, overwriting | `name`, `spec_yaml` | Saved path, image count, whether this content was already previewed |
| `read_spec` | Returns a saved spec | `name` | YAML text |
| `render_preview` | Renders a few low-resolution, low-sample frames from every camera | `spec_name`, `frames` (default 2, 1 to 6) | Summary (annotations per category, images without targets, image count of the full run, a rough `estimated_time` for the full run) plus one image per camera and frame with masks, boxes and class names drawn on |
| `estimate_time` | Renders one frame at full quality and extrapolates the run time | `spec_name`, optional `num_frames` | `human` (e.g. "about 3 h 10 min (2 h 40 min to 3 h 40 min)"), `seconds`, `range_s`, breakdown (assets, physics, render), `per_image_s`, `basis`, `device` |
| `start_generation` | Starts the full run as a background job | `spec_name`, `user_approved`, optional `num_frames` | Job status (`id`, `state`, `dataset`, ...) and `estimated_time` from the latest preview or benchmark |
| `job_status` | Reports job progress | optional `job_id` | One job: `state` (`running`, `finished`, `failed`, `cancelled`), `images_done`, `images_total`, `eta_s`, `elapsed_s`, `result` or `error`. Without `job_id`: the 10 latest jobs |
| `cancel_job` | Stops a running job | `job_id` | Job status |
| `dataset_summary` | Summarises a finished dataset | `name` (a saved spec name, which uses its `output_dir`, or a folder name under `datasets/`), `samples` (default 3, at most 6) | Images per camera, annotations per category, object sizes (COCO small/medium/large), images without targets, file locations, plus labelled sample images |
| `list_devices` | Reports the render backend and devices | none | Blender version, CPUs and GPUs, or why Blender is not available |

`inspect_asset`, `render_preview` and `estimate_time` send MCP progress notifications while they render.

## Safety model

These rules are enforced by the server, not left to the model:

- **Workspace-only writes.** Every file the server writes, including specs, previews, jobs and dataset output (`output_dir`), must be inside the workspace. A spec whose `output_dir` points outside it is rejected.
- **Read-only extra folders.** Mesh, texture and HDRI paths in a spec may point into the workspace or into a `--read-dir` folder. Anything else is rejected.
- **Preview and approval gate.** `start_generation` is refused unless the spec's current content has been previewed with `render_preview`, and the call states `user_approved=true`. The assistant is told to set that only after you said to go ahead. Previews are keyed by a hash of the spec content that ignores `num_frames`, `output_dir` and the whole `render` section (samples, default resolution, device). You can therefore preview, then raise the frame count or render quality, and start without a new preview. Any other change (objects, clutter, lighting, cameras, including a camera's own `resolution`) needs a new preview.
- **One job at a time.** A second `start_generation` is refused while another job started through the same workspace is still running. (Runs you start yourself with `synth generate` are not counted.)
- **Jobs survive disconnects.** Each job is a separate `synth generate --events-json` process in its own session. Closing the client or restarting the server does not stop it, and a restarted server still reports on it from `jobs/<id>.json` and `jobs/<id>.log`.
- **Cancel stops Blender too.** `cancel_job` terminates the job's whole process group, including the Blender process. Images already rendered are kept.
- **Resume.** Starting generation again for the same spec skips every frame whose images already exist, so a cancelled or failed job resumes where it stopped.

## Workspace layout

```
<workspace>/
  <name>.yaml        dataset specs, one per name
  assets/            your meshes, textures and HDRIs (any layout)
  datasets/<name>/   generated datasets (default output_dir: datasets/<spec name>)
  previews/          preview renders, one folder per spec content hash, and asset thumbnails
  jobs/              <id>.json (job record) and <id>.log (job output) per generation job
```

Relative paths inside a spec resolve against the workspace root, for example `assets/bracket.stl` or `datasets/brackets`. Files in `--read-dir` folders are referenced by absolute path, as `workspace_info` lists them. To give the assistant your meshes, copy them into `assets/` or start the server with `--read-dir`.

`dataset_summary` accepts a spec name, so any `output_dir` inside the workspace works.

## Troubleshooting

- **Blender not found.** Run `synth devices` in the same environment. Put `blender` on `PATH`, install `bpy`, or set `SYNTH_BLENDER=/path/to/blender`. If you set `SYNTH_BLENDER`, the MCP client must pass it to the server: add it to the client's environment for that server (Claude Desktop: an `"env": {"SYNTH_BLENDER": "..."}` entry next to `args`; Claude Code: `claude mcp add -e SYNTH_BLENDER=... synthesizer -- ...`). The `list_devices` tool shows what the server sees.
- **The first preview is slow.** The first render converts meshes and starts Blender, and Cycles may compile GPU kernels. Later previews are faster. On CPU a preview usually takes 5 to 60 seconds.
- **Tool call times out.** Some clients stop waiting on a tool after a fixed time. `render_preview` and `inspect_asset` render while you wait, so on slow machines lower the preview `frames`, or raise the client's tool timeout (in Claude Code, the `MCP_TOOL_TIMEOUT` environment variable, in milliseconds). Full generation is never affected: it runs as a background job.
- **A job failed.** `job_status` returns the error and the last lines of output. The full log is `<workspace>/jobs/<id>.log`.
- **The server does not start.** Run the exact command from your client config in a terminal. It should start and wait silently for input (stop it with Ctrl+C). An import error means the path points at a Python without Synthesizer installed.
- **"no preview for this spec's current content".** The spec changed after its last preview in a way that affects the scene. Preview again.

## Example conversation

This is an illustrative example, shortened. The server was started with `--read-dir /data/cad`. Real tool output is more detailed.

> **You:** I want to train a detector for the brackets in `/data/cad/bracket_v2.stl`, picked from a tote by a wrist camera. Maybe 2000 images.
>
> **Assistant:** *(calls `workspace_info`, then `inspect_asset` on the file)* The file is 84 units long, so it is probably millimetres (8.4 cm). Here are the front and top views with Z up; the bracket stands correctly. Should the tote hold just brackets, or other parts as clutter too?
>
> **You:** Add some random clutter. Real tote is about 40 by 30 cm.
>
> **Assistant:** *(calls `list_templates`, `get_spec_guide`, writes a spec with a bin workspace and a wrist camera, calls `save_spec` as `brackets_tote`, then `render_preview`)* Here are 2 preview frames with the labels drawn on. Each has 2 to 4 brackets, some partly covered by clutter. The full run would render 2000 images. Do the views and lighting look right?
>
> **You:** Looks good, but make it brighter. Then go ahead.
>
> **Assistant:** *(raises `lighting.irradiance`, saves, previews again)* Brighter version attached. Start the 2000-image run?
>
> **You:** Yes.
>
> **Assistant:** *(calls `start_generation` with `user_approved=true`, later `job_status`)* Running: 140 of 2000 images, about 50 minutes left. *(when finished, calls `dataset_summary`)* Done: 2000 images, 5873 bracket annotations, 12 images without a visible bracket. COCO is in `datasets/brackets_tote/annotations/coco.json`, YOLO in `datasets/brackets_tote/data.yaml`. Three labelled samples attached.
