using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using Object = UnityEngine.Object;

// Import a portable action package into a clean project. No graphics device is required for the measurements.
public static class ForgeActions
{
    [Serializable] public sealed class ExpectedClip
    {
        public string clip, action, target, root_policy;
        public float start, duration_seconds, root_delta_horizontal_m;
        public ForgeRuntimePlayer.MotionSample[] root_motion_samples;
    }

    [Serializable] public sealed class Window { public string foot; public float start_s, end_s; }
    [Serializable] public sealed class Contacts { public Window[] windows; }

    [Serializable] public sealed class Manifest
    {
        public string sha256, source_sha256;
        public string attachment_part, attachment_socket;
        public string cloth_part;
        public float attachment_offset_m;
        public int body_corrective_targets;
        public ExpectedClip[] clips;
    }

    [Serializable] public sealed class Reading
    {
        public string clip, action, bindingRoot, attachmentSocket, clothPart;
        public float duration, rootTravel, horizontalTravel, expectedHorizontalTravel, maxBoneMovement, maxSkinMovement;
        public float maxGripGapM, maxGripAngleDeg;
        public float gripOffsetM, maxClothMovement, maxClothLocalMovement, maxClothMorphWeightChange;
        public int clothTargets;
        public int bodyCorrectiveTargets;
        public float maxBodyMorphWeightChange;
        public float rootDeltaX, rootDeltaZ;
        public bool jumpChecked, jumpLanded, armedSwingChecked;
        public int leftBootVertices, rightBootVertices;
        public int plantedSamples;
        public float maxSoleSlipM, maxSoleClearanceErrorM;
        public float jumpAirSeconds, jumpPeakLowerSoleM, jumpRootRiseM;
        public float jumpStartGroundErrorM, jumpLandingErrorM, jumpMaxPenetrationM;
        public float shoulderLocalSpanDeg, elbowLocalSpanDeg, wristLocalSpanDeg;
        public float armedHandTravelM, otherHandTravelM;
        public int samples, bones, materials;
    }

    [Serializable] public sealed class Report
    {
        public string unity = Application.unityVersion, error;
        public string packageSha256, sourceSha256;
        public bool passed;
        public Reading[] clips;
        public SequenceReading sequence;
    }

    [Serializable] public sealed class SequenceReading
    {
        public int actions, bones;
        public float horizontalTravel, expectedTravel, maximumBoundaryGap, maximumBoneBoundaryGap;
        public bool singleBody, passed;
    }

    static void Require(bool value, string reason)
    {
        if (!value) throw new InvalidDataException(reason);
    }

    // Restrict the anatomical tests to the aligned Forge humanoid. A foreign
    // skeleton can have differently named bones and a different ground plane.
    static bool ReferenceHumanoid(Transform[] bones, Transform root)
    {
        return root.name == "pelvis" &&
            new[] { "spine_01", "spine_02", "chest", "thigh_l", "thigh_r", "upper_arm_l", "upper_arm_r" }
                .All(name => bones.Count(b => b.name == name) == 1);
    }

    static int[] BootVertices(SkinnedMeshRenderer renderer, Transform foot)
    {
        int slot = Array.IndexOf(renderer.bones, foot);
        if (slot < 0) return Array.Empty<int>();
        var weights = renderer.sharedMesh.boneWeights;
        Require(weights.Length == renderer.sharedMesh.vertexCount, "Missing imported body skin weights");
        var result = new List<int>();
        for (int i = 0; i < weights.Length; i++)
        {
            var w = weights[i];
            float influence = (w.boneIndex0 == slot ? w.weight0 : 0) + (w.boneIndex1 == slot ? w.weight1 : 0)
                + (w.boneIndex2 == slot ? w.weight2 : 0) + (w.boneIndex3 == slot ? w.weight3 : 0);
            if (influence > .35f) result.Add(i);
        }
        return result.ToArray();
    }

    sealed class Boot
    {
        readonly int[][] vertices, sole;
        readonly int count;
        readonly Window[] windows;
        Window contact;
        Vector2 anchor, xy;
        public float Low { get; private set; }
        public int Vertices => vertices.Sum(ids => ids.Length);

        public Boot(SkinnedMeshRenderer[] skin, SkinnedMeshRenderer cloth, Transform foot, Window[] support)
        {
            windows = support.Where(w => w.foot == foot.name).ToArray();
            vertices = skin.Select(m => m == cloth ? Array.Empty<int>() : BootVertices(m, foot)).ToArray();
            Require(Vertices >= 3, "Cannot measure imported boot " + foot.name);
            // Identify the bottom 15% of the boot once on the Y-up bind mesh.
            var bind = skin.Select(m => m.sharedMesh.vertices).ToArray();
            var heights = vertices.SelectMany((ids, i) => ids.Select(v => bind[i][v].y)).OrderBy(y => y).ToArray();
            float limit = heights[Mathf.FloorToInt(.15f * (heights.Length - 1))];
            sole = vertices.Select((ids, i) => ids.Where(v => bind[i][v].y <= limit).ToArray()).ToArray();
            count = sole.Sum(ids => ids.Length);
        }

        public void Observe(int mesh, Transform frame, List<Vector3> points)
        {
            if (mesh == 0) { Low = float.PositiveInfinity; xy = Vector2.zero; }
            var pose = frame.localToWorldMatrix;
            foreach (int v in vertices[mesh]) Low = Mathf.Min(Low, pose.MultiplyPoint3x4(points[v]).y);
            foreach (int v in sole[mesh])
            {
                Vector3 xyz = pose.MultiplyPoint3x4(points[v]);
                xy += new Vector2(xyz.x, xyz.z);
            }
        }

        public void Sample(Reading reading, float time, Vector3 travel)
        {
            var active = windows.FirstOrDefault(w => w.start_s - 1e-6f <= time && time <= w.end_s + 1e-6f);
            if (active == null) return;
            Vector2 center = xy / count + new Vector2(travel.x, travel.z);
            if (contact != active) { contact = active; anchor = center; }
            reading.maxSoleSlipM = Mathf.Max(reading.maxSoleSlipM, Vector2.Distance(anchor, center));
            reading.maxSoleClearanceErrorM = Mathf.Max(reading.maxSoleClearanceErrorM, Mathf.Abs(Low - .001f));
            reading.plantedSamples++;
        }
    }

    sealed class BootCheck
    {
        readonly Boot left, right;
        int airSamples;

        public BootCheck(SkinnedMeshRenderer[] skin, SkinnedMeshRenderer cloth, Transform[] bones, Reading reading, Window[] windows)
        {
            left = new Boot(skin, cloth, bones.Single(b => b.name == "foot_l"), windows);
            right = new Boot(skin, cloth, bones.Single(b => b.name == "foot_r"), windows);
            reading.leftBootVertices = left.Vertices;
            reading.rightBootVertices = right.Vertices;
            reading.jumpChecked = reading.action == "jump";
        }

        public void Observe(int mesh, Transform frame, List<Vector3> vertices)
        {
            left.Observe(mesh, frame, vertices);
            right.Observe(mesh, frame, vertices);
        }

        public void Sample(Reading reading, int sample, float rise, float time, Vector3 travel)
        {
            left.Sample(reading, time, travel);
            right.Sample(reading, time, travel);
            if (!reading.jumpChecked) return;
            float low = Mathf.Min(left.Low, right.Low);
            float error = Mathf.Max(Mathf.Abs(left.Low), Mathf.Abs(right.Low));
            if (sample == 0) reading.jumpStartGroundErrorM = error;
            reading.jumpLandingErrorM = error;
            reading.jumpRootRiseM = Mathf.Max(reading.jumpRootRiseM, rise);
            reading.jumpPeakLowerSoleM = Mathf.Max(reading.jumpPeakLowerSoleM, low);
            reading.jumpMaxPenetrationM = Mathf.Max(reading.jumpMaxPenetrationM, -low);
            // Count only elapsed intervals bounded by two airborne samples.
            airSamples = low > .011f ? airSamples + 1 : 0;
            reading.jumpAirSeconds = Mathf.Max(reading.jumpAirSeconds,
                (airSamples - 1) * reading.duration / (reading.samples - 1));
        }

        public void Check(Reading reading)
        {
            Require(reading.maxSoleSlipM <= .003f && reading.maxSoleClearanceErrorM <= .003f,
                "Sliding or airborne planted boot: " + reading.clip);
            if (!reading.jumpChecked) return;
            reading.jumpLanded = reading.jumpStartGroundErrorM <= .01f && reading.jumpLandingErrorM <= .01f
                && reading.jumpMaxPenetrationM <= .005f && reading.jumpAirSeconds >= .2f && reading.jumpRootRiseM > .02f;
            Require(reading.jumpLanded, "Missing supported jump, airborne interval or two-foot landing: " + reading.clip);
        }
    }

    sealed class SwingCheck
    {
        readonly Transform shoulder, elbow, hand, other, chest;
        readonly List<Quaternion> shoulders = new(), elbows = new(), wrists = new();
        Vector3 previousHand, previousOther;

        public SwingCheck(Transform[] bones, Transform socket, Reading reading)
        {
            string side = socket.name == "hand_r" ? "r" : "l";
            chest = bones.Single(b => b.name == "chest");
            shoulder = bones.Single(b => b.name == "upper_arm_" + side);
            elbow = bones.Single(b => b.name == "lower_arm_" + side);
            hand = socket;
            other = bones.Single(b => b.name == (side == "r" ? "hand_l" : "hand_r"));
            Require(hand.parent == elbow && elbow.parent == shoulder, "Weapon socket is outside the expected arm chain");
            reading.armedSwingChecked = true;
        }

        static float Span(List<Quaternion> samples, Quaternion current)
        {
            float span = 0;
            foreach (var previous in samples) span = Mathf.Max(span, Quaternion.Angle(previous, current));
            samples.Add(current);
            return span;
        }

        public void Sample(Reading reading, int sample)
        {
            // Exclude whole-body translation, turns and chest twisting.
            var inverse = Quaternion.Inverse(chest.rotation);
            Vector3 held = inverse * (hand.position - chest.position);
            Vector3 free = inverse * (other.position - chest.position);
            if (sample > 0)
            {
                reading.armedHandTravelM += Vector3.Distance(held, previousHand);
                reading.otherHandTravelM += Vector3.Distance(free, previousOther);
            }
            previousHand = held;
            previousOther = free;
            // Ignore entry and exit blends that can hide a frozen strike.
            float t = (float)sample / (reading.samples - 1);
            if (t < .24f || t > .84f) return;
            reading.shoulderLocalSpanDeg = Mathf.Max(reading.shoulderLocalSpanDeg, Span(shoulders, shoulder.localRotation));
            reading.elbowLocalSpanDeg = Mathf.Max(reading.elbowLocalSpanDeg, Span(elbows, elbow.localRotation));
            reading.wristLocalSpanDeg = Mathf.Max(reading.wristLocalSpanDeg, Span(wrists, hand.localRotation));
        }

        public void Check(Reading reading)
        {
            float reach = Vector3.Distance(hand.position, elbow.position) + Vector3.Distance(elbow.position, shoulder.position);
            Require(reading.shoulderLocalSpanDeg > 4f && reading.elbowLocalSpanDeg > 4f,
                "Frozen shoulder or elbow during armed swing: " + reading.clip);
            Require(reading.armedHandTravelM > .25f * reach && reading.armedHandTravelM > 1.15f * reading.otherHandTravelM,
                "Weapon hand does not drive swing relative to the chest: " + reading.clip);
        }
    }

    public static void Import()
    {
        const string path = "Assets/Actions/asset.glb";
        Directory.CreateDirectory("Evidence");
        var report = new Report();
        try
        {
            var manifest = JsonUtility.FromJson<Manifest>(File.ReadAllText("Assets/Actions/actions.json"));
            Require(manifest.clips != null && manifest.clips.Length > 0, "Missing action manifest");
            const string support = "Assets/Actions/contacts.json";
            var windows = File.Exists(support) ? JsonUtility.FromJson<Contacts>(File.ReadAllText(support)).windows : Array.Empty<Window>();
            using (var hash = System.Security.Cryptography.SHA256.Create())
                report.packageSha256 = BitConverter.ToString(hash.ComputeHash(File.ReadAllBytes(path))).Replace("-", "").ToLowerInvariant();
            Require(report.packageSha256 == manifest.sha256, "Asset differs from the action manifest");
            report.sourceSha256 = manifest.source_sha256;
            AssetDatabase.ImportAsset(path, ImportAssetOptions.ForceSynchronousImport);
            var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(path);
            Require(prefab, "No imported GLB prefab");
            var importedClips = AssetDatabase.LoadAllAssetsAtPath(path).OfType<AnimationClip>().ToArray();
            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            var player = new GameObject("Forge actions").AddComponent<ForgeActionPlayer>();
            player.models = new GameObject[manifest.clips.Length];
            player.bindings = new GameObject[manifest.clips.Length];
            player.clips = new AnimationClip[manifest.clips.Length];
            report.clips = new Reading[manifest.clips.Length];
            for (int i = 0; i < manifest.clips.Length; i++)
            {
                ExpectedClip expected = manifest.clips[i];
                var clip = importedClips.Single(c => c.name == expected.clip);
                Require(Mathf.Abs(clip.length - expected.duration_seconds) < .025f, "Wrong duration: " + clip.name);
                var model = player.models[i] = Object.Instantiate(prefab, player.transform);
                model.name = expected.action + " - " + expected.clip;
                foreach (var animator in model.GetComponentsInChildren<Animator>(true)) animator.enabled = false;
                foreach (var animation in model.GetComponentsInChildren<Animation>(true)) animation.enabled = false;
                var paths = AnimationUtility.GetCurveBindings(clip).Where(b => b.type == typeof(Transform))
                    .Select(b => b.path).Where(p => p.Length > 0).Distinct().ToArray();
                Require(paths.Length > 0, "Missing transform curves: " + clip.name);
                var binding = model.GetComponentsInChildren<Transform>(true).Single(t => paths.All(p => t.Find(p)));
                player.bindings[i] = binding.gameObject;
                player.clips[i] = clip;
                var skin = model.GetComponentsInChildren<SkinnedMeshRenderer>(true);
                var bones = skin.SelectMany(r => r.bones).Where(b => b).Distinct().ToArray();
                Require(bones.Length > 0, "No imported skeleton: " + clip.name);
                clip.SampleAnimation(binding.gameObject, 0);
                var origin = bones.Select(b => b.position).ToArray();
                Transform root = bones.First(b => !bones.Contains(b.parent));
                Vector3 rootStart = root.position;
                Transform attachment = null, socket = null;
                Quaternion gripRotation = Quaternion.identity;
                Vector3 gripOffset = Vector3.zero;
                if (!string.IsNullOrEmpty(manifest.attachment_part))
                {
                    attachment = model.GetComponentsInChildren<Transform>(true).Single(t => t.name == manifest.attachment_part);
                    socket = model.GetComponentsInChildren<Transform>(true).Single(t => t.name == manifest.attachment_socket);
                    Require(attachment.parent == socket && attachment.GetComponentsInChildren<SkinnedMeshRenderer>(true).Length == 0
                        && attachment.GetComponentsInChildren<MeshFilter>(true).Any(m => m.sharedMesh && m.sharedMesh.vertexCount > 0),
                        "Attachment must be a rigid child of its socket");
                    gripRotation = Quaternion.Inverse(socket.rotation) * attachment.rotation;
                    gripOffset = socket.InverseTransformPoint(attachment.position);
                    if (manifest.attachment_offset_m > 0)
                        Require(Mathf.Abs(gripOffset.magnitude - manifest.attachment_offset_m) < .001f, "Grip offset differs from the manifest");
                }
                var originalSkin = new Vector3[skin.Length][];
                var baked = skin.Select(renderer => new Mesh()).ToArray();
                var cloth = string.IsNullOrEmpty(manifest.cloth_part) ? null :
                    skin.Single(r => r.name == manifest.cloth_part || r.transform.parent && r.transform.parent.name == manifest.cloth_part);
                if (cloth) Require(cloth.sharedMesh.blendShapeCount > 0, "Cape deformation targets missing");
                var clothWeights = cloth ? Enumerable.Range(0, cloth.sharedMesh.blendShapeCount)
                    .Select(cloth.GetBlendShapeWeight).ToArray() : Array.Empty<float>();
                Vector3[] clothLocal = null;
                var corrective = skin.Where(r => r != cloth && r.sharedMesh.blendShapeCount > 0).ToArray();
                var initialWeights = corrective.Select(r => Enumerable.Range(0, r.sharedMesh.blendShapeCount)
                    .Select(r.GetBlendShapeWeight).ToArray()).ToArray();
                for (int iSkin = 0; iSkin < skin.Length; iSkin++)
                {
                    skin[iSkin].BakeMesh(baked[iSkin]);
                    originalSkin[iSkin] = baked[iSkin].vertices.Select(v => skin[iSkin].transform.TransformPoint(v) - rootStart).ToArray();
                    Require(originalSkin[iSkin].Length > 0, "Imported skin has no vertices");
                    if (skin[iSkin] == cloth) clothLocal = baked[iSkin].vertices;
                }
                var reading = report.clips[i] = new Reading
                {
                    clip = clip.name, action = expected.action, bindingRoot = binding.name, duration = clip.length,
                    attachmentSocket = socket ? socket.name : "", clothPart = manifest.cloth_part,
                    bones = bones.Length, materials = skin.Sum(r => r.sharedMaterials.Length), samples = 61
                };
                reading.bodyCorrectiveTargets = corrective.Select(r => r.sharedMesh.blendShapeCount).DefaultIfEmpty(0).Max();
                if (manifest.body_corrective_targets > 0)
                    Require(corrective.Length > 0 && corrective.All(r => r.sharedMesh.blendShapeCount == manifest.body_corrective_targets),
                        "Body correction targets missing or inconsistent");
                bool humanoid = ReferenceHumanoid(bones, root);
                if (humanoid)
                {
                    // Aligned actors face +Z. glTFast reverses X, placing the left hand on -X.
                    player.viewOffset = new Vector3(manifest.attachment_socket == "hand_l" ? -9 : 9, 3, 8);
                }
                var boots = humanoid && (expected.action == "jump" || windows.Length > 0)
                    ? new BootCheck(skin, cloth, bones, reading, windows) : null;
                if (boots != null) reading.samples = Mathf.Max(reading.samples, Mathf.RoundToInt(clip.length * 60) + 1);
                var track = new ForgeRuntimePlayer.Track {
                    root_policy = expected.root_policy, root_motion_samples = expected.root_motion_samples };
                SwingCheck swing = null;
                if (humanoid && expected.action == "swing" && attachment && (socket.name == "hand_l" || socket.name == "hand_r"))
                {
                    Require(expected.target == manifest.attachment_part, "Swing target differs from the equipped part");
                    swing = new SwingCheck(bones, socket, reading);
                }
                var points = new List<Vector3>();
                for (int sample = 0; sample < reading.samples; sample++)
                {
                    float time = clip.length * sample / (reading.samples - 1);
                    clip.SampleAnimation(binding.gameObject, time);
                    swing?.Sample(reading, sample);
                    for (int target = 0; target < clothWeights.Length; target++)
                        reading.maxClothMorphWeightChange = Mathf.Max(reading.maxClothMorphWeightChange,
                            Mathf.Abs(cloth.GetBlendShapeWeight(target) - clothWeights[target]));
                    for (int iBody = 0; iBody < corrective.Length; iBody++)
                        for (int target = 0; target < initialWeights[iBody].Length; target++)
                            reading.maxBodyMorphWeightChange = Mathf.Max(reading.maxBodyMorphWeightChange,
                                Mathf.Abs(corrective[iBody].GetBlendShapeWeight(target) - initialWeights[iBody][target]));
                    if (attachment)
                    {
                        reading.maxGripGapM = Mathf.Max(reading.maxGripGapM, Vector3.Distance(attachment.position, socket.TransformPoint(gripOffset)));
                        reading.gripOffsetM = gripOffset.magnitude;
                        reading.maxGripAngleDeg = Mathf.Max(reading.maxGripAngleDeg,
                            Quaternion.Angle(gripRotation, Quaternion.Inverse(socket.rotation) * attachment.rotation));
                    }
                    for (int bone = 0; bone < bones.Length; bone++)
                        reading.maxBoneMovement = Mathf.Max(reading.maxBoneMovement,
                            Vector3.Distance(origin[bone] - rootStart, bones[bone].position - root.position));
                    if (sample % 6 == 0 || boots != null || cloth)
                    {
                        for (int iSkin = 0; iSkin < skin.Length; iSkin++)
                        {
                            bool isCloth = skin[iSkin] == cloth;
                            if (sample % 6 != 0 && boots == null && !isCloth) continue;
                            skin[iSkin].BakeMesh(baked[iSkin]);
                            baked[iSkin].GetVertices(points);
                            Require(points.Count == originalSkin[iSkin].Length, "Skin vertex count changed");
                            boots?.Observe(iSkin, skin[iSkin].transform, points);
                            if (sample % 6 != 0 && !isCloth) continue;
                            for (int vertex = 0; vertex < points.Count; vertex++)
                            {
                                float displacement = Vector3.Distance(originalSkin[iSkin][vertex], skin[iSkin].transform.TransformPoint(points[vertex]) - root.position);
                                if (!isCloth) reading.maxSkinMovement = Mathf.Max(reading.maxSkinMovement, displacement);
                                else
                                {
                                    reading.maxClothMovement = Mathf.Max(reading.maxClothMovement, displacement);
                                    // A frozen mesh carried by a rotating parent can move relative to the hip.
                                    var local = cloth.transform.TransformVector(points[vertex] - clothLocal[vertex]);
                                    reading.maxClothLocalMovement = Mathf.Max(reading.maxClothLocalMovement, local.magnitude);
                                }
                            }
                        }
                        boots?.Sample(reading, sample, root.position.y - rootStart.y, expected.start + time,
                            ForgeRuntimePlayer.Offset(root, track, time));
                    }
                }
                boots?.Check(reading);
                swing?.Check(reading);
                reading.rootTravel = Vector3.Distance(rootStart, root.position);
                Vector3 delta = root.position - rootStart;
                reading.rootDeltaX = delta.x;
                reading.rootDeltaZ = delta.z;
                reading.horizontalTravel = new Vector2(delta.x, delta.z).magnitude;
                reading.expectedHorizontalTravel = expected.root_policy == "in_place" ? 0 : expected.root_delta_horizontal_m;
                if (expected.root_policy != "original")
                    Require(Mathf.Abs(reading.horizontalTravel - reading.expectedHorizontalTravel) < .005f, "Wrong horizontal root travel: " + clip.name);
                if (attachment)
                    Require(reading.maxGripGapM < .001f && reading.maxGripAngleDeg < .1f, "Broken rigid grip: " + clip.name);
                if (cloth)
                {
                    reading.clothTargets = cloth.sharedMesh.blendShapeCount;
                    Require(reading.maxClothMovement > .001f && reading.maxClothLocalMovement > .001f &&
                        reading.maxClothMorphWeightChange > .001f, "Cape is frozen: " + clip.name);
                }
                if (expected.action != "wait")
                {
                    Require(reading.maxBoneMovement > .0001f && reading.maxSkinMovement > .0001f, "Frozen skin: " + clip.name);
                    if (manifest.body_corrective_targets > 0)
                        Require(reading.maxBodyMorphWeightChange > .001f, "Body corrective animation is frozen: " + clip.name);
                }
                foreach (var temporary in baked) Object.DestroyImmediate(temporary);
                model.SetActive(false);
            }
            var camera = new GameObject("View").AddComponent<Camera>();
            camera.orthographic = true;
            camera.orthographicSize = 4.5f;
            camera.clearFlags = CameraClearFlags.SolidColor;
            camera.backgroundColor = new Color(.13f, .17f, .22f);
            player.view = camera;
            if (manifest.clips.Length > 1 && manifest.clips.All(c => c.root_policy != "original" &&
                (c.root_policy != "in_place" || c.root_motion_samples != null && c.root_motion_samples.Length > 0)))
            {
                var runtime = new GameObject("Authored sequence").AddComponent<ForgeRuntimePlayer>();
                runtime.transform.SetParent(player.transform);
                runtime.carrier = new GameObject("Motion carrier").transform;
                runtime.carrier.SetParent(runtime.transform);
                var instance = Object.Instantiate(prefab, runtime.carrier);
                foreach (var animator in instance.GetComponentsInChildren<Animator>(true)) animator.enabled = false;
                foreach (var animation in instance.GetComponentsInChildren<Animation>(true)) animation.enabled = false;
                var animatedPaths = player.clips.SelectMany(c => AnimationUtility.GetCurveBindings(c))
                    .Where(b => b.type == typeof(Transform) && b.path.Length > 0).Select(b => b.path).Distinct().ToArray();
                runtime.binding = instance.GetComponentsInChildren<Transform>(true).Single(t => animatedPaths.All(p => t.Find(p))).gameObject;
                runtime.bones = instance.GetComponentsInChildren<SkinnedMeshRenderer>(true).SelectMany(r => r.bones).Where(b => b).Distinct().ToArray();
                runtime.root = runtime.bones.First(b => !runtime.bones.Contains(b.parent));
                runtime.clips = player.clips;
                runtime.tracks = manifest.clips.Select(c => new ForgeRuntimePlayer.Track {
                    root_policy = c.root_policy, root_motion_samples = c.root_motion_samples }).ToArray();
                runtime.ResetSequence();
                Vector3 initial = runtime.root.position;
                Vector3 expectedDelta = Vector3.zero;
                for (int i = 0; i < manifest.clips.Length; i++)
                {
                    var expected = manifest.clips[i];
                    if (expected.root_policy == "in_place")
                    {
                        var last = expected.root_motion_samples.Last();
                        var translated = runtime.root.parent.TransformVector(new Vector3(-last.x, last.y, last.z));
                        expectedDelta += new Vector3(translated.x, 0, translated.z);
                    }
                    else expectedDelta += new Vector3(report.clips[i].rootDeltaX, 0, report.clips[i].rootDeltaZ);
                    Require(runtime.Current == i, "Sequence played a different action order");
                    runtime.Advance(runtime.clips[i].length);
                }
                Vector3 travel = runtime.root.position - initial;
                report.sequence = new SequenceReading {
                    actions = manifest.clips.Length, bones = runtime.bones.Length, singleBody = runtime.carrier.childCount == 1,
                    horizontalTravel = new Vector2(travel.x, travel.z).magnitude,
                    expectedTravel = expectedDelta.magnitude, maximumBoundaryGap = runtime.MaxBoundaryGap,
                    maximumBoneBoundaryGap = runtime.MaxBoneBoundaryGap,
                    passed = runtime.Complete && runtime.carrier.childCount == 1 && runtime.MaxBoundaryGap < .001f &&
                        runtime.MaxBoneBoundaryGap < .005f && Vector2.Distance(new Vector2(travel.x, travel.z), new Vector2(expectedDelta.x, expectedDelta.z)) < .005f
                };
                Require(report.sequence.passed, "Authored sequence has a discontinuity or wrong root travel");
                runtime.view = camera;
                runtime.viewOffset = player.viewOffset;
                player.runtime = runtime;
                runtime.gameObject.SetActive(false);
            }
            var light = new GameObject("Light").AddComponent<Light>();
            light.type = LightType.Directional;
            light.transform.rotation = Quaternion.Euler(45, -40, 0);
            light.intensity = 1.5f;
            player.Select(0);
            Require(EditorSceneManager.SaveScene(scene, "Assets/ForgeActions.unity"), "Cannot save action player scene");
            report.passed = true;
        }
        catch (Exception exception)
        {
            report.error = exception.ToString();
            Debug.LogException(exception);
        }
        finally
        {
            File.WriteAllText("Evidence/actions-import.json", JsonUtility.ToJson(report, true));
        }
        if (!report.passed) EditorApplication.Exit(1);
    }
}
