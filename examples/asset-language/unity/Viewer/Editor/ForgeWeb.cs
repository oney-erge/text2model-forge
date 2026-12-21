using System;
using System.IO;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;

public static class ForgeWeb
{
    public static string Output => Path.GetFullPath("../Web");
    public const ColorSpace WorkingSpace = ColorSpace.Linear;
    const string PlayerScene = "Assets/Viewer.unity";

    public static void Player()
    {
        if (EditorUserBuildSettings.activeBuildTarget != BuildTarget.WebGL)
            throw new InvalidOperationException("Build the viewer with -buildTarget WebGL.");
        PlayerSettings.companyName = "Forge";
        PlayerSettings.productName = "Performance";
        PlayerSettings.colorSpace = WorkingSpace;
        PlayerSettings.WebGL.compressionFormat = WebGLCompressionFormat.Disabled;
        PlayerSettings.WebGL.dataCaching = false;
        PlayerSettings.WebGL.initialMemorySize = 192;
        PlayerSettings.WebGL.maximumMemorySize = 2048;
        PlayerSettings.stripEngineCode = false;
        PlayerSettings.runInBackground = false;
        CreateScene(PlayerScene, null);
        Directory.CreateDirectory(Output);
        var report = BuildPipeline.BuildPlayer(new[] { PlayerScene }, Output, BuildTarget.WebGL, BuildOptions.None);
        if (report.summary.result != BuildResult.Succeeded)
            throw new InvalidOperationException("Unity Web build failed.");
    }

    public static ForgeStudio CreateScene(string filename, ForgePerformance preview)
    {
        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        var studio = new GameObject("Forge").AddComponent<ForgeStudio>();
        studio.preview = preview;
        var camera = studio.view = new GameObject("Main Camera").AddComponent<Camera>();
        camera.tag = "MainCamera";
        camera.orthographic = true;
        camera.nearClipPlane = .01f;
        camera.farClipPlane = 30;
        camera.clearFlags = CameraClearFlags.SolidColor;
        camera.backgroundColor = new Color(.11f, .16f, .22f);
        RenderSettings.ambientMode = AmbientMode.Flat;
        RenderSettings.ambientLight = new Color(.66f, .69f, .76f);
        RenderSettings.defaultReflectionMode = DefaultReflectionMode.Skybox;
        QualitySettings.pixelLightCount = 3;
        LightSource("Key", new Vector3(33, 212, 0), new Color(1, .94f, .85f), 1.2f);
        LightSource("Fill", new Vector3(11, 114, 0), new Color(.72f, .85f, 1), .72f);
        LightSource("Rim", new Vector3(29, -23, 0), new Color(1, .90f, .78f), 1.5f);
        var floor = GameObject.CreatePrimitive(PrimitiveType.Plane);
        UnityEngine.Object.DestroyImmediate(floor.GetComponent<Collider>());
        floor.transform.localScale = new Vector3(2, 1, 2);
        studio.floor = floor.transform;
        const string material = "Assets/ForgeFloor.mat";
        var surface = AssetDatabase.LoadAssetAtPath<Material>(material);
        if (!surface)
        {
            surface = new Material(Shader.Find("Forge/Floor"));
            AssetDatabase.CreateAsset(surface, material);
        }
        floor.GetComponent<MeshRenderer>().sharedMaterial = surface;
        if (!EditorSceneManager.SaveScene(scene, filename)) throw new IOException("Cannot save " + filename);
        AssetDatabase.SaveAssets();
        return studio;
    }

    static void LightSource(string name, Vector3 rotation, Color color, float intensity)
    {
        var light = new GameObject(name).AddComponent<Light>();
        light.type = LightType.Directional;
        light.transform.eulerAngles = rotation;
        light.color = color;
        light.intensity = intensity;
        light.shadows = LightShadows.None;
    }
}
