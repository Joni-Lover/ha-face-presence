/* Two networks on the Hailo chip: one lists objects (used by objects.py), one describes faces (arcface.py).
   HailoRT switches between them. */
#include <stdlib.h>
#include <string.h>

#include <hailo/hailort.h>

#define CHECK(call) do { hailo_status status = (call); if (status != HAILO_SUCCESS) return status; } while (0)

struct network {
    hailo_hef hef;
    hailo_input_vstream input;
    hailo_output_vstream output;
};

static hailo_vdevice device;
static struct network objects, faces;
static uint32_t classes;
static size_t result_size;
static float *result;

static int load(struct network *network, const char *path, hailo_format_order_t order)
{
    hailo_configure_params_t configuration = {0};
    hailo_configured_network_group group;
    hailo_input_vstream_params_by_name_t input_params;
    hailo_output_vstream_params_by_name_t output_params;
    size_t one = 1;

    CHECK(hailo_create_hef_file(&network->hef, path));
    CHECK(hailo_init_configure_params_by_vdevice(network->hef, device, &configuration));
    CHECK(hailo_configure_vdevice(device, network->hef, &configuration, &group, &one));
    CHECK(hailo_make_input_vstream_params(group, false, HAILO_FORMAT_TYPE_UINT8, &input_params, &one));
    CHECK(hailo_make_output_vstream_params(group, false, HAILO_FORMAT_TYPE_FLOAT32, &output_params, &one));
    output_params.params.user_buffer_format.order = order;
    CHECK(hailo_create_input_vstreams(group, &input_params, 1, &network->input));
    CHECK(hailo_create_output_vstreams(group, &output_params, 1, &network->output));
    return HAILO_SUCCESS;
}

static void unload(struct network *network)
{
    if (network->output)
        (void)hailo_release_output_vstreams(&network->output, 1);
    if (network->input)
        (void)hailo_release_input_vstreams(&network->input, 1);
    if (network->hef)
        (void)hailo_release_hef(network->hef);
    memset(network, 0, sizeof(*network));
}

/* Load the network for objects. The chip stays in use until detect_close, which is also needed after an error. */
int detect_open(const char *path)
{
    hailo_vstream_info_t info;

    CHECK(hailo_create_vdevice(NULL, &device));
    CHECK(load(&objects, path, HAILO_FORMAT_ORDER_HAILO_NMS_BY_CLASS));
    CHECK(hailo_get_output_vstream_info(objects.output, &info));
    classes = info.nms_shape.number_of_classes;
    CHECK(hailo_get_output_vstream_frame_size(objects.output, &result_size));
    result = malloc(result_size);
    return result ? HAILO_SUCCESS : HAILO_OUT_OF_HOST_MEMORY;
}

/* Load the network for faces, after detect_open. */
int describe_open(const char *path)
{
    return load(&faces, path, HAILO_FORMAT_ORDER_AUTO);
}

/* The vector for the picture of a face. HailoRT refuses wrong sizes. */
int describe(const uint8_t *image, size_t size, float *vector, size_t vector_size)
{
    CHECK(hailo_vstream_write_raw_buffer(faces.input, image, size));
    CHECK(hailo_vstream_read_raw_buffer(faces.output, vector, vector_size));
    return HAILO_SUCCESS;
}

/* Let other programs use the chip. */
void detect_close(void)
{
    unload(&faces);
    unload(&objects);
    if (device)
        (void)hailo_release_vdevice(device);
    free(result);
    device = NULL;
    result = NULL;
}

/* The best score of every class, and the boxes of the first class, people, with at least the score `enough`.
   `count` is the number of classes the caller expects, `number` the room for boxes and then how many there are. */
int detect(const uint8_t *image, size_t size, float *scores, uint32_t count, hailo_bbox_float32_t *people,
           uint32_t *number, float enough)
{
    if (count != classes)
        return HAILO_INVALID_ARGUMENT;
    CHECK(hailo_vstream_write_raw_buffer(objects.input, image, size));
    CHECK(hailo_vstream_read_raw_buffer(objects.output, result, result_size));
    /* for every class: the number of boxes, then the boxes */
    const float *next = result;
    uint32_t room = *number;
    *number = 0;
    for (uint32_t i = 0; i < classes; i++) {
        uint32_t boxes = (uint32_t)*next++;
        scores[i] = 0;
        for (uint32_t box = 0; box < boxes; box++) {
            hailo_bbox_float32_t found;
            memcpy(&found, next, sizeof(found));
            next += sizeof(found) / sizeof(*next);
            if (found.score > scores[i])
                scores[i] = found.score;
            if (i == 0 && found.score >= enough && *number < room)
                people[(*number)++] = found;
        }
    }
    return HAILO_SUCCESS;
}

const char *detect_error(int status)
{
    return hailo_get_status_message(status);
}
