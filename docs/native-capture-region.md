# Native capture region

The default remains the full native client. In Live gameplay, select the exact Windows game window and enter optional normalized client coordinates x1,y1,x2,y2, such as `0.1,0.2,0.9,0.95`. Run a capture-only preview to verify the crop, then explicitly authorize exploration or model-only play. The region is cleared when the profile or window selection changes. The setting is recorded with each session, not silently persisted as an authorization for a different window.

CLI: `visual-explore-live --capture-region 0.1,0.2,0.9,0.95` (with the normal required profile/window/key/authorization flags), or `hybrid-live --capture-region ... --authorize-model` with the normal model and input options.

Each coordinate is finite and between 0 and 1; each dimension must cover at least 5% of the client and at least two desktop pixels. Pixel bounds are rounded outward and clamped within the client. Only the crop is captured, recorded or given to the model. Pointer coordinates are normalized to the crop and translated into desktop pixels. Full client identity, focus, occlusion, geometry, freshness, target ownership and input scope checks still apply. A moved or resized window requires fresh observation before dispatch.

A crop may conceal relevant gameplay events. This is an operator-selected observation scope, not semantic state equality or a privacy guarantee beyond the chosen region. Blank crops fail closed for input and remain inspectable in preview. Cropped play cannot load a full-frame catalog, champion or objective because their coordinates may differ. Native rewards remain unknown and cropped observations cannot promote skills.
