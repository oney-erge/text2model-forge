using System;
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
        public float duration_seconds, root_delta_horizontal_m;
        public ForgeRuntimePlayer.MotionSample[] root_motion_samples;
    }

    [Serializable] public sealed class Manifest
    {
        public string sha256;
        public string attachment_part, attachment_socket;
        public string cloth_part;
        public float attachment_offset_m;
        public int body_corrective_targets;
        public ExpectedClip[] clips;
    }

    [Serializable] public sealed class Reading
    {
        public string clip, bindingRoot;
        public float duration, rootTravel, horizontalTravel, expectedHorizontalTravel, maxBoneMovement, maxSkinMovement;
        public float maxGripGapM, maxGripAngleDeg;
        public float gripOffsetM, maxClothMovement;
        public int clothTargets;
        public int bodyCorrectiveTargets;
        public float maxBodyMorphWeightChange;
        public float rootDeltaX, rootDeltaZ;
        public int samples, bones, materials;
    }

    [Serializable] public sealed class Report
    {
        public string unity = Application.unityVersion, error;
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

    public static void Import()
    {
        const string path = "Assets/Actions/asset.glb";
        Directory.CreateDirectory("Evidence");
        var report = new Report();
        try
        {
            var manifest = JsonUtility.FromJson<Manifest>(File.ReadAllText("Assets/Actions/actions.json"));
            Require(manifest.clips != null && manifest.clips.Length > 0, "Missing action manifest");
            using (var hash = System.Security.Cryptography.SHA256.Create())
                Require(BitConverter.ToString(hash.ComputeHash(File.ReadAllBytes(path))).Replace("-", "").ToLowerInvariant() == manifest.sha256,
                    "Asset differs from the action manifest");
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
                    Require(attachment.parent == socket && attachment.GetComponentsInChildren<SkinnedMeshRenderer>(true).Length == 0,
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
                var corrective = skin.Where(r => r != cloth && r.sharedMesh.blendShapeCount > 0).ToArray();
                var initialWeights = corrective.Select(r => Enumerable.Range(0, r.sharedMesh.blendShapeCount)
                    .Select(r.GetBlendShapeWeight).ToArray()).ToArray();
                for (int iSkin = 0; iSkin < skin.Length; iSkin++)
                {
                    skin[iSkin].BakeMesh(baked[iSkin]);
                    originalSkin[iSkin] = baked[iSkin].vertices.Select(v => skin[iSkin].transform.TransformPoint(v) - rootStart).ToArray();
                    Require(originalSkin[iSkin].Length > 0, "Imported skin has no vertices");
                }
                var reading = report.clips[i] = new Reading
                {
                    clip = clip.name, bindingRoot = binding.name, duration = clip.length,
                    bones = bones.Length, materials = skin.Sum(r => r.sharedMaterials.Length), samples = 61
                };
                reading.bodyCorrectiveTargets = corrective.Select(r => r.sharedMesh.blendShapeCount).DefaultIfEmpty(0).Max();
                if (manifest.body_corrective_targets > 0)
                    Require(corrective.Length > 0 && corrective.All(r => r.sharedMesh.blendShapeCount == manifest.body_corrective_targets),
                        "Body correction targets missing or inconsistent");
                for (int sample = 0; sample <= 60; sample++)
                {
                    clip.SampleAnimation(binding.gameObject, clip.length * sample / 60f);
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
                    if (sample % 6 == 0)
                    {
                        for (int iSkin = 0; iSkin < skin.Length; iSkin++)
                        {
                            skin[iSkin].BakeMesh(baked[iSkin]);
                            Vector3[] points = baked[iSkin].vertices;
                            Require(points.Length == originalSkin[iSkin].Length, "Skin vertex count changed");
                            for (int vertex = 0; vertex < points.Length; vertex++)
                            {
                                float displacement = Vector3.Distance(originalSkin[iSkin][vertex], skin[iSkin].transform.TransformPoint(points[vertex]) - root.position);
                                reading.maxSkinMovement = Mathf.Max(reading.maxSkinMovement, displacement);
                                if (skin[iSkin] == cloth) reading.maxClothMovement = Mathf.Max(reading.maxClothMovement, displacement);
                            }
                        }
                    }
                }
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
                    Require(reading.maxClothMovement > .001f, "Cape is frozen: " + clip.name);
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
