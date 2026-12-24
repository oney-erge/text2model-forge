using System;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using Object = UnityEngine.Object;

// Verify clean imports of the portable project, including serialized scene links.
// Unity -batchmode -nographics -projectPath ... -executeMethod ForgeDesktop.Verify -quit
public static class ForgeDesktop
{
    [Serializable] public sealed class Cloth
    {
        public string name;
        public int vertices, shapes, fixedVertices;
        public float peakTravel;
        public Vector3[] trajectory;
    }

    // The garment has no skeleton of its own. Measure actual baked vertex
    // positions relative to the socket, excluding the actor's rigid motion.
    public static Cloth[] ReadCloth(ForgePerformance.Actor actor, float[] timeline)
    {
        var garments = actor.model.GetComponentsInChildren<SkinnedMeshRenderer>(true)
            .Where(s => s.sharedMesh && s.sharedMesh.blendShapeCount > 0 &&
                s.sharedMesh.GetBlendShapeName(0).StartsWith("cloth_pose_", StringComparison.Ordinal));
        return garments.Select(skin =>
        {
            var row = new Cloth { name = skin.name, vertices = skin.sharedMesh.vertexCount,
                shapes = skin.sharedMesh.blendShapeCount, trajectory = new Vector3[timeline.Length] };
            var mesh = new Mesh();
            try
            {
                var maxima = new float[row.vertices];
                var vertices = new System.Collections.Generic.List<Vector3>(row.vertices);
                actor.Sample(timeline[0]);
                skin.BakeMesh(mesh);
                var initial = mesh.vertices;
                for (int i = 0; i < timeline.Length; ++i)
                {
                    actor.Sample(timeline[i]);
                    skin.BakeMesh(mesh);
                    mesh.GetVertices(vertices);
                    Vector3 sum = Vector3.zero;
                    for (int j = 0; j < row.vertices; ++j)
                    {
                        Vector3 delta = vertices[j] - initial[j];
                        maxima[j] = Mathf.Max(maxima[j], delta.magnitude);
                        sum += delta;
                    }
                    row.trajectory[i] = sum / row.vertices;
                }
                row.fixedVertices = maxima.Count(x => x < .0001f);
                row.peakTravel = maxima.Max();
                if (maxima.Any(x => !float.IsFinite(x)) || row.fixedVertices < 2 || row.peakTravel < .001f)
                    throw new InvalidDataException("Missing garment pins or deformation on " + skin.name);
                return row;
            }
            finally { Object.DestroyImmediate(mesh); }
        }).ToArray();
    }

    [Serializable] sealed class Reference
    {
        public Cloth[] cloth;
        public string sourceSha256;
        public float[] timeline, opening, distance;
        public string[] fingerBones;
        public string[] digitNames;
        public float[] digitOpening;
        public float[] flexion;
        public bool articulated;
        public bool passed;
    }

    [Serializable] sealed class Measurement
    {
        public string model, sourceSha256;
        public int garments;
        public float peakClothError;
        public int samples, fingerJoints;
        public float peakOpeningError, peakDistanceError, peakFlexionError, peakDigitError;
    }

    [Serializable] sealed class Results
    {
        public string unity = Application.unityVersion;
        public Measurement[] scenes;
        public bool passed, visual_approval;
    }

    public static void Verify()
    {
        var scenes = Directory.GetFiles("Assets/Models", "*.unity").OrderBy(p => p).ToArray();
        if (scenes.Length == 0) throw new InvalidDataException("No portable scenes.");
        var results = new Results { scenes = scenes.Select(Check).ToArray(), passed = true, visual_approval = false };
        File.WriteAllText("Evidence/desktop.json", JsonUtility.ToJson(results, true));
    }

    static Measurement Check(string file)
    {
        var model = Path.GetFileNameWithoutExtension(file);
        var reference = JsonUtility.FromJson<Reference>(File.ReadAllText("Evidence/" + model + ".json"));
        if (!reference.passed || reference.timeline.Length < 2 ||
            reference.opening.Length != reference.timeline.Length || reference.distance.Length != reference.timeline.Length)
            throw new InvalidDataException("Missing Editor measurements for " + model);
        using var hash = SHA256.Create();
        using var stream = File.OpenRead("Assets/Models/" + model + ".glb");
        var digest = BitConverter.ToString(hash.ComputeHash(stream)).Replace("-", "").ToLowerInvariant();
        EditorSceneManager.OpenScene(file.Replace('\\', '/'), OpenSceneMode.Single);
        var viewer = Object.FindAnyObjectByType<ForgeStudio>();
        if (!viewer || !viewer.preview || digest != viewer.preview.sourceSha256 || digest != reference.sourceSha256)
            throw new InvalidDataException("Scene and model mismatch for " + model);
        viewer.Bind(viewer.preview);
        var actor = viewer.Actor;
        var garments = ReadCloth(actor, reference.timeline);
        if ((reference.cloth?.Length ?? 0) != garments.Length)
            throw new InvalidDataException("Garment count changed for " + model);
        var row = new Measurement { model = model, sourceSha256 = digest, samples = reference.timeline.Length };
        row.fingerJoints = actor.fingers.Length;
        row.garments = garments.Length;
        foreach (var garment in garments)
        {
            var match = reference.cloth.Single(c => c.name == garment.name);
            if (garment.shapes != match.shapes || garment.vertices != match.vertices ||
                garment.fixedVertices != match.fixedVertices || garment.trajectory.Length != match.trajectory.Length)
                throw new InvalidDataException("Garment import changed for " + model);
            var error = garment.trajectory.Zip(match.trajectory, Vector3.Distance).Max();
            row.peakClothError = Mathf.Max(row.peakClothError, error,
                Mathf.Abs(match.peakTravel - garment.peakTravel));
        }
        var bends = new float[row.fingerJoints];
        var levels = new float[ForgePerformance.Actor.DigitNames.Length];
        bool compareDigits = reference.digitNames != null && reference.digitNames.Length > 0;
        if (compareDigits && (!reference.digitNames.SequenceEqual(ForgePerformance.Actor.DigitNames) ||
            reference.digitOpening == null || reference.digitOpening.Length != levels.Length * row.samples))
            throw new InvalidDataException("Missing digit channels for " + model);
        if ((row.fingerJoints > 0 || reference.articulated) &&
            (!reference.articulated || !reference.fingerBones.SequenceEqual(actor.fingers.Select(t => t.name))
             || reference.flexion.Length != row.samples * row.fingerJoints))
            throw new InvalidDataException("Missing finger animation for " + model);
        for (int i = 0; i < row.samples; i++)
        {
            actor.Sample(reference.timeline[i]);
            actor.Flexion(bends);
            for (int k = 0; k < bends.Length; k++)
                row.peakFlexionError = Mathf.Max(row.peakFlexionError,
                    Mathf.Abs(bends[k] - reference.flexion[i * bends.Length + k]));
            row.peakOpeningError = Mathf.Max(row.peakOpeningError,
                Mathf.Abs(actor.FingerOpening(levels) - reference.opening[i]));
            if (compareDigits)
                for (int k = 0; k < levels.Length; k++)
                    row.peakDigitError = Mathf.Max(row.peakDigitError,
                        Mathf.Abs(levels[k] - reference.digitOpening[i * levels.Length + k]));
            row.peakDistanceError = Mathf.Max(row.peakDistanceError, Mathf.Abs(actor.SocketOffset().magnitude - reference.distance[i]));
        }
        if (row.peakClothError > .0001f || row.peakOpeningError > .001f || row.peakDistanceError > .0001f ||
            row.peakFlexionError > .02f || row.peakDigitError > .001f)
            throw new InvalidDataException("The fresh import disagrees with playback for " + model);
        Object.DestroyImmediate(actor.model);
        return row;
    }
}
