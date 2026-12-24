using System;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text.RegularExpressions;
using UnityEditor;
using UnityEngine;
using Object = UnityEngine.Object;

// Import the continuous GLB once in Unity and publish the exact imported references as a Web bundle.
public static class ForgeBundle
{
    [Serializable] public sealed class Reading
    {
        public string unity = Application.unityVersion, importer, sourceSha256, bundleSha256, colorSpace;
        public string model, clip, socket, weapon, binding, error;
        public string[] shapes;
        public string[] handMaterials;
        public string[] propMaterials;
        public bool handVertexColor, handUv0;
        public ForgeDesktop.Cloth[] cloth;
        public int handRoughnessMaps;
        public int sampleHz = 120, samples, fingerMeshes, changingShapes;
        public float seconds, minOpening = 1, maxOpening, maxFingerTravel, maxSocketTravel;
        public float maxSkeletalTravel, maxCorrectiveDeltaAtExtremes;
        public float peakGripOffsetVariation, minDistance, maxDistance;
        public float peakGripRotationDeg, peakGripFrameDrift, bodyYaw;
        public bool rigid, independentWeapon, closes, opens, releases, passed;
        public float[] timeline, opening, distance;
        public string[] fingerBones;
        public string[] digitNames;
        public float[] digitOpening;
        public int[] weightedVertices;
        public float[] flexion, peakFlexion;
        public bool articulated;
    }

    static string Arg(string key)
    {
        string[] args = Environment.GetCommandLineArgs();
        int i = Array.IndexOf(args, key);
        if (i < 0 || i + 1 >= args.Length || !Regex.IsMatch(args[i + 1], @"\A[A-Za-z0-9_-]+\z"))
            throw new ArgumentException("Expected identifier for " + key);
        return args[i + 1];
    }

    static string Digest(string file)
    {
        using var sha = SHA256.Create();
        using var stream = File.OpenRead(file);
        return BitConverter.ToString(sha.ComputeHash(stream)).Replace("-", "").ToLowerInvariant();
    }

    static void Require(bool condition, string reason)
    {
        if (!condition) throw new InvalidDataException(reason);
    }

    public static void Model()
    {
        Require(EditorUserBuildSettings.activeBuildTarget == BuildTarget.WebGL, "Select the WebGL build target.");
        // The bundle compiles its own PBR shader variants. A gamma bundle in a
        // linear player overexposes every material, including the bare hands.
        PlayerSettings.colorSpace = ForgeWeb.WorkingSpace;
        var report = new Reading { model = Arg("-forgeName"), socket = Arg("-forgeSocket"), weapon = Arg("-forgeWeapon") };
        report.colorSpace = PlayerSettings.colorSpace.ToString();
        string source = "Assets/Models/" + report.model + ".glb";
        string target = Path.Combine(ForgeWeb.Output, "models");
        string evidence = Path.Combine(target, report.model + ".json");
        Directory.CreateDirectory(target);
        try
        {
            report.sourceSha256 = Digest(source);
            AssetDatabase.ImportAsset(source, ImportAssetOptions.ForceSynchronousImport);
            report.importer = AssetImporter.GetAtPath(source)?.GetType().FullName;
            Require(report.importer == "GLTFast.Editor.GltfImporter", "Expected Unity glTFast.");
            var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(source);
            var clip = AssetDatabase.LoadAllAssetsAtPath(source).OfType<AnimationClip>().Single();
            var paths = AnimationUtility.GetCurveBindings(clip).Where(b => b.type == typeof(Transform))
                .Select(b => b.path).Where(p => p.Length > 0).Distinct().ToArray();
            Require(paths.Length > 0, "No transform animation curves.");
            var root = prefab.GetComponentsInChildren<Transform>(true).Single(t => paths.All(p => t.Find(p)));
            report.binding = AnimationUtility.CalculateTransformPath(root, prefab.transform);
            report.clip = clip.name;
            report.seconds = clip.length;
            string asset = "Assets/Models/" + report.model + ".asset";
            var take = AssetDatabase.LoadAssetAtPath<ForgePerformance>(asset);
            if (!take)
            {
                take = ScriptableObject.CreateInstance<ForgePerformance>();
                AssetDatabase.CreateAsset(take, asset);
            }
            take.sourceSha256 = report.sourceSha256;
            take.prefab = prefab;
            take.clip = clip;
            take.binding = report.binding;
            take.socket = report.socket;
            take.weapon = report.weapon;
            EditorUtility.SetDirty(take);
            AssetDatabase.SaveAssets();

            ForgeWeb.CreateScene("Assets/Models/" + report.model + ".unity", take);
            var actor = new ForgePerformance.Actor(take);
            try
            {
                Measure(actor, report);
                report.cloth = ForgeDesktop.ReadCloth(actor, report.timeline);
                if (Environment.GetCommandLineArgs().Contains("-forgeCloth"))
                    Require(report.cloth.Length > 0, "Expected an animated cloth surface in this take.");
                if (Environment.GetCommandLineArgs().Contains("-forgeArticulated"))
                    Require(report.articulated, "The imported hand lacks a complete, weighted and animated finger rig.");
                if (!Environment.GetCommandLineArgs().Contains("-forgeFixedControl"))
                {
                    Require(report.changingShapes > 0 && report.maxFingerTravel > .003f,
                        "The imported blendshapes did not move the posed hand.");
                    Require(report.rigid && report.independentWeapon && report.maxSocketTravel > .01f,
                        "The sword must leave the hand independently.");
                    Require(report.peakGripFrameDrift < .001f,
                        "The closed grip slipped or twisted by at least 1 mm at the handle.");
                    Require(report.opens && report.closes && report.releases, "Expected open, close and release in sequence.");
                }
            }
            finally { Object.DestroyImmediate(actor.model); }

            string filename = report.model + ".bundle";
            var build = new AssetBundleBuild
            {
                assetBundleName = filename,
                assetNames = new[] { asset },
                addressableNames = new[] { "performance" }
            };
            var manifest = BuildPipeline.BuildAssetBundles(target, new[] { build },
                BuildAssetBundleOptions.ChunkBasedCompression | BuildAssetBundleOptions.StrictMode,
                BuildTarget.WebGL);
            Require(manifest && manifest.GetAllAssetBundles().Contains(filename), "AssetBundle build failed.");
            report.bundleSha256 = Digest(Path.Combine(target, filename));
            report.passed = true;
        }
        catch (Exception ex)
        {
            report.error = ex.Message;
            throw;
        }
        finally { File.WriteAllText(evidence, JsonUtility.ToJson(report, true)); }
    }

    static void Measure(ForgePerformance.Actor actor, Reading r)
    {
        r.rigid = !actor.prop.GetComponentInChildren<SkinnedMeshRenderer>() &&
            actor.prop.GetComponentsInChildren<MeshFilter>().Any(m => m.sharedMesh.vertexCount > 0);
        r.independentWeapon = !actor.prop.IsChildOf(actor.hand);
        // A transient glTF default can render in the editor and disappear when
        // the bundle is loaded by a different player. Every slot must persist.
        var propMaterials = actor.prop.GetComponentsInChildren<MeshRenderer>(true)
            .SelectMany(s => s.sharedMaterials).Distinct().ToArray();
        Require(propMaterials.Length > 0, "Missing rigid prop material slots.");
        foreach (var m in propMaterials)
            Require(m && m.shader && m.shader.name != "Hidden/InternalErrorShader"
                && AssetDatabase.Contains(m) && !string.IsNullOrEmpty(AssetDatabase.GetAssetPath(m)),
                "The prop needs explicit materials that survive asset bundle export.");
        r.propMaterials = propMaterials.Select(m => m.name).ToArray();
        r.fingerMeshes = actor.hands.Length;
        var materials = actor.hands.SelectMany(s => s.sharedMaterials).Distinct().ToArray();
        r.handMaterials = materials.Select(m => m.name).ToArray();
        r.handVertexColor = actor.hands.Length > 0 && actor.hands.All(s =>
            s.sharedMesh.HasVertexAttribute(UnityEngine.Rendering.VertexAttribute.Color));
        r.handUv0 = actor.hands.Length > 0 && actor.hands.All(s =>
            s.sharedMesh.HasVertexAttribute(UnityEngine.Rendering.VertexAttribute.TexCoord0));
        foreach (var m in materials)
        {
            Require(m && m.shader && m.shader.name != "Hidden/InternalErrorShader", "Missing hand material shader.");
            if (!m.HasProperty("metallicRoughnessTexture") || !m.GetTexture("metallicRoughnessTexture")) continue;
            Require(m.IsKeywordEnabled("_METALLICGLOSSMAP") && r.handUv0, "Unbound hand roughness texture.");
            r.handRoughnessMaps++;
        }
        var shapes = actor.hands.SelectMany(s => Enumerable.Range(0, s.sharedMesh.blendShapeCount)
            .Where(i => ForgePerformance.Actor.IsFinger(s.sharedMesh.GetBlendShapeName(i)))
            .Select(i => (renderer: s, index: i))).ToArray();
        r.shapes = shapes.Select(x => x.renderer.sharedMesh.GetBlendShapeName(x.index)).ToArray();
        float[] lo = Enumerable.Repeat(float.MaxValue, shapes.Length).ToArray(), hi = new float[shapes.Length];
        r.samples = Mathf.CeilToInt(r.seconds * r.sampleHz) + 1;
        r.timeline = new float[r.samples];
        r.opening = new float[r.samples];
        r.digitNames = ForgePerformance.Actor.DigitNames;
        r.digitOpening = new float[r.samples * r.digitNames.Length];
        r.distance = new float[r.samples];
        int digits = actor.fingers.Length;
        r.fingerBones = actor.fingers.Select(t => t.name).ToArray();
        r.weightedVertices = new int[digits];
        r.flexion = new float[r.samples * digits];
        r.peakFlexion = new float[digits];
        if (digits > 0)
        {
            foreach (var renderer in actor.hands)
            {
                var map = renderer.bones.Select(b => Array.IndexOf(actor.fingers, b)).ToArray();
                foreach (var item in renderer.sharedMesh.GetAllBoneWeights())
                    if (item.weight > 0 && map[item.boneIndex] >= 0)
                        r.weightedVertices[map[item.boneIndex]]++;
            }
        }
        var offsets = new Vector3[r.samples];
        var orientations = new Quaternion[r.samples];
        r.bodyYaw = actor.bodyYaw;
        int tightest = 0, widest = 0;
        r.minDistance = float.MaxValue;
        for (int i = 0; i < r.samples; i++)
        {
            r.timeline[i] = Mathf.Min(i / (float)r.sampleHz, r.seconds);
            actor.Sample(r.timeline[i]);
            actor.Flexion(r.flexion, i * digits);
            for (int k = 0; k < digits; k++)
                r.peakFlexion[k] = Mathf.Max(r.peakFlexion[k], r.flexion[i * digits + k]);
            offsets[i] = actor.SocketOffset();
            orientations[i] = Quaternion.Inverse(actor.hand.rotation) * actor.prop.rotation;
            r.distance[i] = offsets[i].magnitude;
            r.maxDistance = Mathf.Max(r.maxDistance, r.distance[i]);
            r.minDistance = Mathf.Min(r.minDistance, r.distance[i]);
            float open = r.opening[i] = actor.FingerOpening(r.digitOpening, i * r.digitNames.Length);
            if (open < r.minOpening) { tightest = i; r.minOpening = open; }
            if (open > r.maxOpening) { widest = i; r.maxOpening = open; }
            if (open > .8f) r.opens = true;
            if (r.opens && open < .1f) r.closes = true;
            if (r.closes && open > .8f) r.releases = true;
            for (int k = 0; k < shapes.Length; k++)
            {
                float value = shapes[k].renderer.GetBlendShapeWeight(shapes[k].index);
                lo[k] = Mathf.Min(lo[k], value);
                hi[k] = Mathf.Max(hi[k], value);
            }
        }
        r.changingShapes = Enumerable.Range(0, shapes.Length).Count(i => hi[i] - lo[i] > .1f);
        // Require three serial phalanges per digit for this hand schema. A
        // morph-only control can still be imported without -forgeArticulated.
        string[] expected = new[] { "index", "little", "middle", "ring", "thumb" }
            .SelectMany(name => Enumerable.Range(1, 3).Select(i => "finger_" + name + "_" + i)).ToArray();
        r.articulated = r.fingerBones.SequenceEqual(expected) &&
            actor.fingers.Select((t, i) => t.parent == (i % 3 == 0 ? actor.hand : actor.fingers[i-1])).All(ok => ok) &&
            r.weightedVertices.All(n => n > 0) && r.peakFlexion.All(degrees => degrees > .1f);
        for (int i = 0; i < r.samples; i++)
        {
            float delta = Vector3.Distance(offsets[tightest], offsets[i]);
            r.maxSocketTravel = Mathf.Max(r.maxSocketTravel, delta);
            if (r.opening[i] >= .05f) continue;
            r.peakGripOffsetVariation = Mathf.Max(r.peakGripOffsetVariation, delta);
            // A rigid prop can pivot in a closed hand with zero offset error.
            // Bound displacement at the same handle radius as adaptive_mount.
            var rotation = Quaternion.Inverse(orientations[tightest]) * orientations[i];
            float halfSine = new Vector3(rotation.x, rotation.y, rotation.z).magnitude;
            float angle = 2 * Mathf.Atan2(halfSine, Mathf.Abs(rotation.w));
            r.peakGripRotationDeg = Mathf.Max(r.peakGripRotationDeg, angle * Mathf.Rad2Deg);
            float radius = 2 * offsets[tightest].magnitude;
            r.peakGripFrameDrift = Mathf.Max(r.peakGripFrameDrift, delta + 2 * radius * halfSine);
        }

        // Compare actual skinned vertices at the two extremes in the same wrist frame.
        foreach (var renderer in actor.hands)
        {
            var mesh = new Mesh();
            Vector3[] Local(int i, bool bonesOnly = false)
            {
                actor.Sample(r.timeline[i]);
                if (bonesOnly)
                    for (int k = 0; k < renderer.sharedMesh.blendShapeCount; k++)
                        renderer.SetBlendShapeWeight(k, 0);
                renderer.BakeMesh(mesh);
                Matrix4x4 matrix = actor.hand.worldToLocalMatrix * renderer.transform.localToWorldMatrix;
                return Array.ConvertAll(mesh.vertices, vertex => matrix.MultiplyPoint3x4(vertex));
            }
            try
            {
                var a = Local(tightest);
                var b = Local(widest);
                for (int j = 0; j < a.Length; j++)
                    r.maxFingerTravel = Mathf.Max(r.maxFingerTravel, Vector3.Distance(a[j], b[j]));
                if (digits > 0)
                {
                    // The finger hierarchy must drive the surface even with
                    // every morph muted. Only the transient instance is sampled.
                    var closed = Local(tightest, true);
                    var open = Local(widest, true);
                    for (int j = 0; j < closed.Length; j++)
                    {
                        r.maxSkeletalTravel = Mathf.Max(r.maxSkeletalTravel, Vector3.Distance(closed[j], open[j]));
                        r.maxCorrectiveDeltaAtExtremes = Mathf.Max(r.maxCorrectiveDeltaAtExtremes,
                            Mathf.Max(Vector3.Distance(a[j], closed[j]), Vector3.Distance(b[j], open[j])));
                    }
                }
            }
            finally { Object.DestroyImmediate(mesh); }
        }
        r.articulated &= r.maxSkeletalTravel > .003f;
    }
}
