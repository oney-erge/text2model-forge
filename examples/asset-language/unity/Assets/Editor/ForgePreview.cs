using System;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using Object = UnityEngine.Object;

// Unity -batchmode -projectPath <staged project> -executeMethod ForgePreview.Import -quit
public static class ForgePreview
{
    const string SceneFile = "Assets/ForgePreview.unity";
    const string Evidence = "Evidence";
    const int Hertz = 60;

    [Serializable]
    sealed class Reading
    {
        public int revision, samples, capeBones, weaponVertices, helmetVertices;
        public string sha256, importer, clip, bindingRoot, capeColor, screenshot, error;
        public float seconds, travelM, peakSupportErrorM, peakGripErrorM, peakGripAngleDeg;
        public float shoulderTravelM, capeSwingDeg, weaponTravelM, jumpRiseM;
        public float firstAirS = -1, lastAirS = -1, landingErrorM;
        public float[] peakStepS = new float[4], stepHeightM = new float[4];
        public bool passed;
    }

    [Serializable]
    sealed class Report
    {
        public string unity = Application.unityVersion, graphics = SystemInfo.graphicsDeviceType.ToString();
        public string scene, error;
        public int sampleHz = Hertz;
        public Reading[] revisions = new Reading[6];
        public bool passed;
    }

    static void Require(bool ok, string reason)
    {
        if (!ok) throw new InvalidDataException(reason);
    }

    public static void Import()
    {
        var report = new Report();
        Directory.CreateDirectory(Evidence);
        try
        {
            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            var player = new GameObject("Revision player").AddComponent<ForgePlayer>();
            Stage(player);
            for (int i = 0; i < report.revisions.Length; i++)
            {
                var row = report.revisions[i] = new Reading { revision = i };
                try
                {
                    Load(player, row);
                    Observe(player, row);
                    player.Orbit(i == 1 ? 158 : 30);
                    player.Seek(i >= 4 ? 8f / 3 + .5f : player.clips[i].length * .375f);
                    if (SystemInfo.graphicsDeviceType != GraphicsDeviceType.Null)
                        row.screenshot = Capture(player.view, i);
                    player.Seek(0);
                    player.models[i].SetActive(false);
                    row.passed = true;
                }
                catch (Exception e)
                {
                    row.error = e.Message;
                    if (player.models[i]) player.models[i].SetActive(false);
                    Debug.LogException(e);
                }
            }
            var rows = report.revisions;
            Require(rows.All(r => r.passed), "Import or motion check failed. See Evidence/report.json.");
            Require(rows[0].weaponVertices == rows[1].weaponVertices &&
                rows[1].weaponVertices != rows[2].weaponVertices &&
                rows.Skip(2).All(r => r.weaponVertices == rows[2].weaponVertices),
                "Weapon geometry did not change at the mace edit.");
            Require(rows.Take(5).All(r => r.helmetVertices == rows[0].helmetVertices) &&
                rows[5].helmetVertices != rows[4].helmetVertices, "Helmet geometry change missing.");
            player.Select(5);
            player.Orbit(30);
            Require(EditorSceneManager.SaveScene(scene, SceneFile), "Could not save scene.");
            EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(SceneFile, true) };
            AssetDatabase.SaveAssets();
            report.scene = SceneFile;
            report.passed = true;
        }
        catch (Exception e)
        {
            report.error = e.Message;
            throw;
        }
        finally
        {
            File.WriteAllText(Evidence + "/report.json", JsonUtility.ToJson(report, true));
        }
    }

    static void Load(ForgePlayer player, Reading row)
    {
        int i = row.revision;
        string file = $"Assets/Models/{i}.glb";
        using (var hash = SHA256.Create())
            row.sha256 = BitConverter.ToString(hash.ComputeHash(File.ReadAllBytes(file))).Replace("-", "").ToLowerInvariant();
        AssetDatabase.ImportAsset(file, ImportAssetOptions.ForceSynchronousImport);
        row.importer = AssetImporter.GetAtPath(file)?.GetType().FullName;
        Require(row.importer == "GLTFast.Editor.GltfImporter", "Expected Unity glTFast for " + file);
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(file);
        var clips = AssetDatabase.LoadAllAssetsAtPath(file).OfType<AnimationClip>().ToArray();
        Require(prefab && clips.Length == 1, "Expected one imported model and clip in " + file);
        var model = player.models[i] = Object.Instantiate(prefab);
        model.name = $"{i} - {ForgePlayer.Titles[i]}";
        model.SetActive(true);
        foreach (var animator in model.GetComponentsInChildren<Animator>(true)) animator.enabled = false;
        foreach (var legacy in model.GetComponentsInChildren<Animation>(true)) legacy.enabled = false;
        var clip = player.clips[i] = clips[0];
        row.clip = clip.name;
        row.seconds = clip.length;
        var paths = AnimationUtility.GetCurveBindings(clip).Where(b => b.type == typeof(Transform))
            .Select(b => b.path).Where(p => p.Length > 0).Distinct().ToArray();
        Require(paths.Length > 0, "No transform animation curves.");
        // An importer can add a scene container. Resolve all curve paths against a single root.
        var root = model.GetComponentsInChildren<Transform>(true).Single(t => paths.All(p => t.Find(p)));
        row.bindingRoot = root.name;
        player.bindings[i] = root.gameObject;
        player.Select(i);
    }

    static Transform Node(GameObject root, string name)
    {
        var matches = root.GetComponentsInChildren<Transform>(true).Where(t => t.name == name).ToArray();
        Require(matches.Length > 0, "Missing " + name);
        // Secondary materials can create same-named mesh children.
        return matches.Single(t => matches.All(other => other == t || other.IsChildOf(t)));
    }

    static int Vertices(Transform node) =>
        node.GetComponentsInChildren<MeshFilter>().Sum(m => m.sharedMesh.vertexCount);

    static void Cloth(GameObject root, Reading row)
    {
        var cape = Node(root, "cape");
        var skins = cape.GetComponentsInChildren<SkinnedMeshRenderer>();
        var bones = skins.SelectMany(s => s.bones).Distinct().ToArray();
        row.capeBones = bones.Length;
        Require(row.capeBones == 7, "Cape skin needs seven joints.");
        Transform parent = Node(root, "body");
        for (int j = 0; j <= 6; j++)
        {
            var bone = Node(root, "mantle_" + j);
            Require(bones.Contains(bone) && bone.parent == parent, "Broken shoulder chain at " + j);
            parent = bone;
        }
        var materials = skins.SelectMany(s => s.sharedMaterials).Where(m => m &&
            m.name.StartsWith("cloth", StringComparison.Ordinal) && !m.name.StartsWith("cloth_trim")).Distinct().ToList();
        Require(materials.Count > 0, "Cape has no bound cloth material.");
        ColorUtility.TryParseHtmlString(row.revision == 0 ? "#244DC2" : "#BD1939", out var expected);
        foreach (var material in materials)
        {
            Require(material.shader && material.shader.name != "Hidden/InternalErrorShader", "Missing cape shader.");
            string property = new[] { "baseColorFactor", "_BaseColor", "_Color" }.First(material.HasProperty);
            Color color = material.GetVector(property);
            // Built-in glTFast writes gamma values, other shader paths can expose linear RGB.
            float Error(Color c) => ((Vector4)c - (Vector4)expected).magnitude;
            if (Error(color.gamma) < Error(color)) color = color.gamma;
            row.capeColor = "#" + ColorUtility.ToHtmlStringRGB(color);
            Require(Error(color) < .035f, "Unexpected cape color " + row.capeColor);
        }
    }

    static void Observe(ForgePlayer player, Reading row)
    {
        int index = row.revision;
        var model = player.models[index];
        var body = Node(model, "body");
        var hand = Node(model, "hand_right");
        var weapon = Node(model, "weapon");
        var left = Node(model, "foot_left");
        var right = Node(model, "foot_right");
        var shoulder = Node(model, "mantle_0");
        Cloth(model, row);
        Require(weapon.IsChildOf(hand) && !weapon.GetComponentInChildren<SkinnedMeshRenderer>(),
            "Weapon must be a rigid child of the right hand.");
        Require(Node(model, "shield").IsChildOf(Node(model, "forearm_left")), "Detached shield.");
        row.weaponVertices = Vertices(weapon);
        row.helmetVertices = Vertices(Node(model, "helmet"));
        Require(row.weaponVertices > 0 && row.helmetVertices > 0, "Missing rigid geometry.");

        float walk = index < 3 ? 2f : 8f / 3;
        bool jump = index >= 4;
        Require(Mathf.Abs(row.seconds - walk - (jump ? 1 : 0)) < .003f, "Unexpected clip duration.");
        var start = body.position;
        var handRotation = Quaternion.Inverse(hand.rotation) * weapon.rotation;
        var restMantle = shoulder.localRotation;
        var startWeapon = weapon.position;
        row.samples = Mathf.RoundToInt(row.seconds * Hertz) + 1;
        for (int tick = 0; tick < row.samples; tick++)
        {
            float t = tick / (float)Hertz;
            player.Seek(t);
            row.peakGripErrorM = Mathf.Max(row.peakGripErrorM, Vector3.Distance(hand.position, weapon.position));
            row.peakGripAngleDeg = Mathf.Max(row.peakGripAngleDeg,
                Quaternion.Angle(handRotation, Quaternion.Inverse(hand.rotation) * weapon.rotation));
            row.shoulderTravelM = Mathf.Max(row.shoulderTravelM, Vector3.Distance(shoulder.position,
                body.TransformPoint(0, .520f, -.211f)));
            row.capeSwingDeg = Mathf.Max(row.capeSwingDeg, Quaternion.Angle(restMantle, shoulder.localRotation));
            if (t <= walk)
            {
                int k = Mathf.Min(3, Mathf.FloorToInt(t * 4 / walk));
                var stance = k % 2 == 0 ? left : right;
                var moving = k % 2 == 0 ? right : left;
                var target = new Vector3(stance == left ? -.139f : .139f, .118f, .30f * k);
                row.peakSupportErrorM = Mathf.Max(row.peakSupportErrorM, Vector3.Distance(stance.position, target));
                float height = moving.position.y - .118f;
                if (height > row.stepHeightM[k])
                {
                    row.stepHeightM[k] = height;
                    row.peakStepS[k] = t;
                }
                row.travelM = body.position.z - start.z;
                row.weaponTravelM = Vector3.Distance(startWeapon, weapon.position);
            }
            else
            {
                row.jumpRiseM = Mathf.Max(row.jumpRiseM, body.position.y - start.y);
                if (Mathf.Min(left.position.y, right.position.y) > .138f)
                {
                    if (row.firstAirS < 0) row.firstAirS = t;
                    row.lastAirS = t;
                }
            }
        }
        row.landingErrorM = Mathf.Max(
            Vector3.Distance(left.position, new Vector3(-.139f, .118f, .90f)),
            Vector3.Distance(right.position, new Vector3(.139f, .118f, .90f)));
        Require(row.peakGripErrorM < .002f && row.peakGripAngleDeg < .2f && row.weaponTravelM > .85f,
            "Weapon slipped or failed to follow the hand.");
        Require(row.shoulderTravelM < .002f && row.capeSwingDeg > 1, "Cape attachment or swing failed.");
        Require(Mathf.Abs(row.travelM - .9f) < .008f && row.peakSupportErrorM < .008f, "Walk or stance failed.");
        for (int k = 0; k < 4; k++)
            Require(Mathf.Abs(row.peakStepS[k] - (k + .5f) * walk / 4) < .035f &&
                Mathf.Abs(row.stepHeightM[k] - .109f) < .01f, "Wrong foot lift or step timing at " + k);
        if (jump) Require(Mathf.Abs(row.jumpRiseM - .332f) < .015f &&
            Mathf.Abs(row.firstAirS - walk - .25f) < .035f && Mathf.Abs(row.lastAirS - walk - .75f) < .035f,
            "Jump apex or airborne interval failed.");
        Require(row.landingErrorM < .008f, "Feet did not settle at the end of the clip.");
    }

    static void Stage(ForgePlayer player)
    {
        var camera = player.view = new GameObject("Main Camera").AddComponent<Camera>();
        camera.tag = "MainCamera";
        camera.orthographic = true;
        camera.orthographicSize = 1.55f;
        camera.clearFlags = CameraClearFlags.SolidColor;
        camera.backgroundColor = new Color(.064f, .09f, .146f);
        player.Orbit(30);
        RenderSettings.ambientMode = AmbientMode.Flat;
        RenderSettings.ambientLight = new Color(.39f, .43f, .5f);
        Lamp("Key", new Vector3(38, 210, 0), new Color(1, .91f, .78f), 1.3f, true);
        Lamp("Fill", new Vector3(18, 110, 0), new Color(.62f, .81f, 1), .78f, false);
        Lamp("Rim", new Vector3(22, -18, 0), new Color(.96f, .77f, .55f), 1.4f, false);
        var baseDisc = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
        baseDisc.name = "Slate plinth";
        baseDisc.transform.position = new Vector3(0, -.066f, .45f);
        baseDisc.transform.localScale = new Vector3(2.96f, .066f, 2.96f);
        const string path = "Assets/Slate.mat";
        var slate = AssetDatabase.LoadAssetAtPath<Material>(path);
        if (!slate)
        {
            slate = new Material(Shader.Find("Standard")) { color = new Color(.17f, .24f, .31f) };
            AssetDatabase.CreateAsset(slate, path);
        }
        baseDisc.GetComponent<Renderer>().sharedMaterial = slate;
    }

    static void Lamp(string name, Vector3 rotation, Color color, float intensity, bool shadows)
    {
        var light = new GameObject(name).AddComponent<Light>();
        light.type = LightType.Directional;
        light.transform.eulerAngles = rotation;
        light.intensity = intensity;
        light.color = color;
        light.shadows = shadows ? LightShadows.Soft : LightShadows.None;
    }

    static string Capture(Camera camera, int index)
    {
        string filename = $"{index}.png";
        var prior = RenderTexture.active;
        var target = RenderTexture.GetTemporary(1024, 1024, 24, RenderTextureFormat.ARGB32);
        var pixels = new Texture2D(1024, 1024, TextureFormat.RGB24, false);
        try
        {
            camera.targetTexture = target;
            camera.Render();
            RenderTexture.active = target;
            pixels.ReadPixels(new Rect(0, 0, 1024, 1024), 0, 0);
            pixels.Apply();
            File.WriteAllBytes(Path.Combine(Evidence, filename), pixels.EncodeToPNG());
            return filename;
        }
        finally
        {
            camera.targetTexture = null;
            RenderTexture.active = prior;
            RenderTexture.ReleaseTemporary(target);
            Object.DestroyImmediate(pixels);
        }
    }
}
