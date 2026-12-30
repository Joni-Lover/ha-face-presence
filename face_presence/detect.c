/* One network with a list of found objects as its output, on the Hailo chip. Used by objects.py. */
#include <stdlib.h>
#include <string.h>

#include <hailo/hailort.h>

#define CHECK(call) do { hailo_status status = (call); if (status != HAILO_SUCCESS) return status; } while (0)

static hailo_vdevice device;
static hailo_hef hef;
static hailo_output_vstream output;
static hailo_input_vstream input;
static uint32_t classes;
static size_t result_size;
static float *result;

/* Load the network. The chip stays in use until detect_close, which is also needed after an error. */
int detect_open(const char *path)
{
    hailo_configure_params_t configuration = {0};
    hailo_configured_network_group network;
    hailo_input_vstream_params_by_name_t input_params;
    hailo_output_vstream_params_by_name_t output_params;
    hailo_vstream_info_t info;
    size_t one = 1;

    CHECK(hailo_create_vdevice(NULL, &device));
    CHECK(hailo_create_hef_file(&hef, path));
    CHECK(hailo_init_configure_params_by_vdevice(hef, device, &configuration));
    CHECK(hailo_configure_vdevice(device, hef, &configuration, &network, &one));
    CHECK(hailo_make_input_vstream_params(network, false, HAILO_FORMAT_TYPE_UINT8, &input_params, &one));
    CHECK(hailo_make_output_vstream_params(network, false, HAILO_FORMAT_TYPE_FLOAT32, &output_params, &one));
    output_params.params.user_buffer_format.order = HAILO_FORMAT_ORDER_HAILO_NMS_BY_CLASS;
    CHECK(hailo_create_input_vstreams(network, &input_params, 1, &input));
    CHECK(hailo_create_output_vstreams(network, &output_params, 1, &output));
    CHECK(hailo_get_output_vstream_info(output, &info));
    classes = info.nms_shape.number_of_classes;
    CHECK(hailo_get_output_vstream_frame_size(output, &result_size));
    result = malloc(result_size);
    return result ? HAILO_SUCCESS : HAILO_OUT_OF_HOST_MEMORY;
}

/* Let other programs use the chip. */
void detect_close(void)
{
    if (output)
        (void)hailo_release_output_vstreams(&output, 1);
    if (input)
        (void)hailo_release_input_vstreams(&input, 1);
    if (hef)
        (void)hailo_release_hef(hef);
    if (device)
        (void)hailo_release_vdevice(device);
    free(result);
    output = NULL;
    input = NULL;
    hef = NULL;
    device = NULL;
    result = NULL;
}

/* The best score of every class; `count` is the number of classes the caller expects. */
int detect(const uint8_t *image, size_t size, float *scores, uint32_t count)
{
    if (count != classes)
        return HAILO_INVALID_ARGUMENT;
    CHECK(hailo_vstream_write_raw_buffer(input, image, size));
    CHECK(hailo_vstream_read_raw_buffer(output, result, result_size));
    /* for every class: the number of boxes, then the boxes */
    const float *next = result;
    for (uint32_t i = 0; i < classes; i++) {
        uint32_t boxes = (uint32_t)*next++;
        scores[i] = 0;
        for (uint32_t box = 0; box < boxes; box++) {
            hailo_bbox_float32_t found;
            memcpy(&found, next, sizeof(found));
            next += sizeof(found) / sizeof(*next);
            if (found.score > scores[i])
                scores[i] = found.score;
        }
    }
    return HAILO_SUCCESS;
}

const char *detect_error(int status)
{
    return hailo_get_status_message(status);
}
