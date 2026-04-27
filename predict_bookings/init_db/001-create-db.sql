CREATE SCHEMA ml_model;
CREATE TABLE ml_model.booking (
	id int4 NULL primary key,
	property_id int4 NOT NULL,
	book_id int8 NOT NULL,
	modified timestamp NULL,
	created timestamp NULL,
	check_in_date date NULL,
	check_out_date date NULL,
	rooms_per_property int4 NULL,
	rooms_booked int4 NULL,
	status text NULL,
	referer text NULL,
	currency text NULL,
	price float8 NULL,
	tax float8 NULL,
	room_id int4 NULL,
	num_adult int4 NULL,
	num_child int4 NULL,
	master_id int4 NULL,
	property_name text NULL,
	city text NULL,
	latitude float8 NULL,
	longitude float8 NULL,
	property_type_id int8 NULL,
	room_type_qty numeric NULL,
	api_source_value int4 NULL
);

CREATE TABLE ml_model.new_predictions (
    book_id int8 primary key not null,
	cancelled float4 not null,
	confirmed float4 not null,
	created timestamp not null,
	modified timestamp not null
);

CREATE TABLE ml_model.modified_predictions (
    book_id int8 primary key not null,
	cancelled float4 not null,
	confirmed float4 not null,
	modified timestamp not null
);